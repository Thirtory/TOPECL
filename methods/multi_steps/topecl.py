from os.path import join

import math
import numpy as np
import torch
from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import GradScaler, autocast
from torch.distributions.multivariate_normal import MultivariateNormal
from torchvision import datasets, transforms
import random

from backbone.topecl_net import TOPECLNet
from methods.multi_steps.finetune_il import Finetune_IL
from argparse import ArgumentParser
from utils.toolkit import accuracy, count_parameters, tensor2numpy, cal_bwf, mean_class_recall, cal_class_avg_acc, cal_avg_forgetting, cal_openset_test_metrics

EPSILON = 1e-4
HALF = True

def add_special_args(parser: ArgumentParser) -> ArgumentParser:
    parser.add_argument('--backbone_pretrained', type=str, help='')
    parser.add_argument('--text_encoder', type=str, help='')
    parser.add_argument('--text_encoder_pretrained', type=str, help='')
    parser.add_argument('--sample_per_class', type=int, help='')
    parser.add_argument('--text_template', type=str, help='')
    parser.add_argument('--semantic_scale', type=float, help='')
    parser.add_argument('--mlp1_dim', type=int, help='')
    parser.add_argument('--mlp2_dim', type=int, help='')
    parser.add_argument('--stage2_epoch', type=int, help='')
    parser.add_argument('--infer_eval_mode', type=list, help='')
    parser.add_argument('--fe_lrscale_firstepoch', type=float, help='')
    return parser

class TOPECL(Finetune_IL):
    def __init__(self, logger, config):
        super().__init__(logger, config)
        self._incre_type = 'cil'
        self.sample_per_class = config.sample_per_class
        self.class_means = torch.Tensor([])
        self.class_covs = torch.Tensor([])
        self.radius = 0.0
        self._class_to_idx = None
        self.cid2tid = {}
        for i, step in enumerate(self._increment_steps):
            for j in range(step):
                self.cid2tid[sum(self._increment_steps[:i])+j] = i+1
        self.eval_mode = self._config.infer_eval_mode
                
    def prepare_task_data(self, data_manager):
        super().prepare_task_data(data_manager)

        if self._class_to_idx is None:
            self._class_to_idx = data_manager.class_to_idx
            self._idx_to_class = dict((value, key) for key, value in self._class_to_idx.items())

        self.new_class_names = [self._idx_to_class[i] for i in range(self._known_classes, self._total_classes)]
        self._logger.info('New Task classnames: {}'.format(self.new_class_names))
        
    def _get_text_encoder(self, text_encoder, pretrained)->nn.Module:
        if 'openai_' in text_encoder:
            import clip
            model, _ = clip.load(text_encoder.replace('openai_', ''), device='cpu', jit=False)
            model = model if HALF else model.float()
            model.forward = model.encode_text
            return clip.tokenize, model
        elif 'open_clip_' in text_encoder:
            import open_clip
            model, _, preprocess = open_clip.create_model_and_transforms(text_encoder.replace('open_clip_', ''), pretrained, precision='fp16' if HALF else 'fp32', device='cuda')
            model.forward = model.encode_text
            return open_clip.get_tokenizer(text_encoder.replace('open_clip_', '')), model
        else:
            raise NotImplementedError('Text Encoder {} not supported'.format(text_encoder))
        
    def _get_feature_extractor(self, backbone, pretrained)->nn.Module:
        if 'timm_' in backbone:
            import timm
            pretrained = '' if pretrained is None else pretrained
            model = timm.create_model(backbone.replace('timm_', '')+pretrained, pretrained=True)
            model.head = nn.Identity()
            model.feature_dim = model.embed_dim
            return model
        elif 'openai_' in backbone:
            import clip
            model, _ = clip.load(backbone.replace('openai_', ''), device='cpu', jit=False)
            model.float()
            setattr(model, 'feature_dim', model.text_projection.shape[1])
            model.forward = model.encode_image
            return model
        elif 'open_clip_' in backbone:
            import open_clip
            model, _, preprocess = open_clip.create_model_and_transforms(backbone.replace('open_clip_', ''), pretrained, precision='fp16' if HALF else 'fp32', device='cuda')
            model.forward = model.encode_image
            model.feature_dim = model.visual.output_dim
            return model
        else:
            raise NotImplementedError('Backbone {} not supported'.format(backbone))
    
    def prepare_model(self, checkpoint=None):
        if self._network is None:
            self.text_tokenizer, self.text_enc = self._get_text_encoder(self._config.text_encoder, self._config.text_encoder_pretrained)
            fe = self._get_feature_extractor(self._config.backbone, self._config.backbone_pretrained)
            self._network = TOPECLNet(self._logger, fe, fix_proto=True, mlp1_dim=self._config.mlp1_dim, mlp2_dim=self._config.mlp2_dim)
            self._network.freeze_FE()
            self._network.logit_scale_textemb.requires_grad = True
            self._network.logit_scale_etf.requires_grad = True
        else:
            self._network.freeze_FE()
            self._network.logit_scale_textemb.requires_grad = False
            self._network.logit_scale_etf.requires_grad = False
        if self._cur_task==0:
            self._network.activate_FE()
        self._network.before_train()
        self.text_enc.cuda()
        with torch.no_grad():
            with autocast():
                self._network.update_proto(self.text_enc(self.text_tokenizer([self._config.text_template.format(cls_name) for cls_name in self.new_class_names]).cuda()).clone().detach())
        self.text_enc.cpu()

        self._logger.info('All params: {}'.format(count_parameters(self._network)+count_parameters(self.peft if hasattr(self, 'peft') else None)))
        self._logger.info('Trainable params: {}'.format(count_parameters(self._network, True)+count_parameters(self.peft if hasattr(self, 'peft') else None, True)))
        self._network = self._network.cuda()
        if checkpoint is not None:
            msg = self._network.load_state_dict(checkpoint['state_dict'], strict=False)
            self._logger.info(msg.missing_keys)
            self._logger.info(msg.unexpected_keys)
            self.class_means = checkpoint['class_means']
            self.class_covs = checkpoint['class_covs']

    def _old_etf_mask(self, targets, old_etf_logits):
        if old_etf_logits is None:
            return torch.logical_or(targets, torch.ones_like(targets)).to(targets.device)
        msk = torch.logical_or(targets<self._known_classes, old_etf_logits.argmax(dim=1)<self._known_classes).to(targets.device)
        msk = torch.logical_and(targets<old_etf_logits.shape[1], msk).to(targets.device)
        return msk

    def _forward_and_compute_loss(self, model, inputs, targets, task_begin, task_end, input_feature=False):
        if inputs.shape[0] == 0:
            return torch.zeros([]).cuda(), torch.zeros([]).cuda(), torch.zeros([]).cuda(), None, None, None
        if input_feature:
            features = inputs
        else:
            if self._cur_task==0:
                with torch.enable_grad():
                    features = model.feature_extractor(inputs)
            else:
                with torch.no_grad():
                    features = model.feature_extractor(inputs)
        with autocast():
            tmp = model.adapter1(features)
            lan_logits = model.linear_textemb(tmp)
            etf_logits = model.linear_orth(model.adapter2(tmp))
            old_etf_logits = None
            if model.old_adapter2 is not None:
                old_fea2 = model.old_adapter2.forward_up(model.adapter2.forward_down(tmp))
                old_fea2 = old_fea2 + tmp if model.old_adapter2.is_residual else old_fea2
                old_etf_logits = model.old_linear_orth(old_fea2)
        
        lan_loss = F.cross_entropy(lan_logits[:,task_begin:task_end], targets)
        etf_loss = F.cross_entropy(etf_logits[:,:], targets)
        msk = self._old_etf_mask(targets, old_etf_logits)
        old_etf_loss = F.cross_entropy(old_etf_logits[msk], targets[msk]) if old_etf_logits is not None and old_etf_logits[msk].shape[0]!=0 else torch.zeros([]).cuda()
        return lan_loss, etf_loss, old_etf_loss, lan_logits, etf_logits, old_etf_logits
    
    def _forward_and_compute_etf_loss(self, model, inputs, targets, task_begin, task_end, input_feature=False, only_etf=False):
        if inputs.shape[0] == 0:
            return torch.zeros([]).cuda(), torch.zeros([]).cuda(), None, None
        if input_feature:
            features = inputs
        else:
            if self._cur_task==0:
                with torch.enable_grad():
                    with autocast():
                        features = model.feature_extractor(inputs)
            else:
                with torch.no_grad():
                    with autocast():
                        features = model.feature_extractor(inputs)
        with autocast():
            tmp = model.adapter1(features)
            etf_logits = model.linear_orth(model.adapter2(tmp))
            old_etf_logits = None
            if not only_etf and model.old_adapter2 is not None:
                old_fea2 = model.old_adapter2.forward_up(model.adapter2.forward_down(tmp))
                old_fea2 = old_fea2 + tmp if model.old_adapter2.is_residual else old_fea2
                old_etf_logits = model.old_linear_orth(old_fea2)
        
        etf_loss = F.cross_entropy(etf_logits[:,:], targets)
        msk = self._old_etf_mask(targets, old_etf_logits)
        old_etf_loss = F.cross_entropy(old_etf_logits[msk], targets[msk]) if old_etf_logits is not None and old_etf_logits[msk].shape[0]!=0 else torch.zeros([]).cuda()
        return etf_loss, old_etf_loss, etf_logits, old_etf_logits

    def _gen_pse_data(self, mean, cov, sample_per_class):
        # Ref: https://github.com/GengDavid/SLCA/blob/main/models/slca.py#L205
        sampled_data = []
        sampled_label = []
        cls_bd = self._total_classes
        for cls_id in range(cls_bd):
            num_samples = sample_per_class
            class_mean, class_cov = mean[cls_id], cov[cls_id]
            m = MultivariateNormal(class_mean, class_cov)
            sampled_data_single = m.sample(sample_shape=(num_samples,))
            sampled_data.append(sampled_data_single)                
            sampled_label.extend([cls_id]*num_samples)
        if len(sampled_data) == 0:
            return torch.Tensor([]).float(), torch.Tensor([]).long()
        sampled_data = torch.cat(sampled_data, dim=0).float()
        sampled_label = torch.tensor(sampled_label).long()
        return sampled_data, sampled_label

    def _gen_pse_similar_data(self, x, y, total_classes):
        similar_transforms = transforms.Compose([
            transforms.RandomResizedCrop(size=224, scale=(0.2, 1.)),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomChoice([
                transforms.RandomRotation((85,95)),
                transforms.RandomRotation((265,275)),]),
            transforms.ColorJitter(brightness=63/255),
        ])
        new_x, new_y = similar_transforms(x.clone().detach()).to(x.device), (y.clone().detach()+total_classes*1).to(y.device)
        return new_x, new_y

    def _decay_class_mean(self, class_means):
        decay_part = 0.0
        rtr = torch.Tensor(class_means.shape).to(class_means.device)
        for cls_id in range(class_means.shape[0]):
            decay = self.cid2tid[cls_id] / (self._cur_task+1) * decay_part
            rtr[cls_id] = class_means[cls_id] * (1-decay_part+decay)
        return rtr

    def _epoch_train(self, model, train_loader, optimizer, scheduler, task_begin=None, task_end=None, task_id=None, true_data=True, sync_data=True):
        # Use module-level flags directly; expanded/removed constant branches below
        EPOCH_SAMPLE = True
        ### normal training
        losses, lan_losses, etf_losses, old_etf_losses = 0., 0., 0., 0.
        lan_correct, etf_correct, old_etf_correct, total, old_valid_total, pse_old_valid_total = torch.zeros([]).cuda(), torch.zeros([]).cuda(), torch.zeros([]).cuda(), 0, 0, 0
        ### pseudo_replay training
        pse_lan_losses, pse_etf_losses, pse_old_etf_losses = 0., 0., 0.
        pse_lan_correct, pse_etf_correct, pse_old_etf_correct, pse_total = torch.zeros([]).cuda(), torch.zeros([]).cuda(), torch.zeros([]).cuda(), 0
        ### back map loss
        back_map_losses = 0.

        model.activate_adapt()
        model.train()
        # pseudo_num = 256
        # if self._cur_task >= 0:
        #     pse_inputs, pse_targets = self._gen_pse_data(self._decay_class_mean(self.class_means), self.class_covs, self.sample_per_class*pseudo_num)
        if EPOCH_SAMPLE:
            epoch_pse_inputs, epoch_pse_targets = self._gen_pse_data(self._decay_class_mean(self.class_means), self.class_covs, self.sample_per_class*len(train_loader))
            epoch_random_idx = torch.randperm(epoch_pse_inputs.size(0))
        for i, (_, inputs, targets) in enumerate(train_loader):
            optimizer.zero_grad()

            ### normal training
            inputs, targets = inputs.cuda(), targets.cuda()
            with autocast():
                lan_loss, etf_loss, old_etf_loss, lan_logits, etf_logits, old_etf_logits = self._forward_and_compute_loss(model, inputs, targets, 0, task_end) if true_data else self._forward_and_compute_loss(model, torch.tensor([]).cuda(), torch.tensor([]).cuda(), 0, task_end)
            lan_preds = torch.max(lan_logits[:,:task_end], dim=1)[1] if lan_logits is not None else None
            etf_preds = torch.max(etf_logits[:,:task_end], dim=1)[1] if etf_logits is not None else None
            old_etf_preds = torch.max(old_etf_logits[:,:task_end], dim=1)[1] if old_etf_logits is not None else None

            ### pseudo_replay training
            pse_lan_loss, pse_etf_loss = torch.zeros([]).cuda(), torch.zeros([]).cuda()
            if not EPOCH_SAMPLE:
                pse_inputs, pse_targets = self._gen_pse_data(self._decay_class_mean(self.class_means), self.class_covs, self.sample_per_class)
                random_idx = torch.randperm(pse_inputs.size(0))
                pse_inputs, pse_targets = pse_inputs[random_idx], pse_targets[random_idx]
            if EPOCH_SAMPLE:
                cls_bd = self._total_classes
                random_idx = epoch_random_idx[i*cls_bd*self.sample_per_class:(i+1)*cls_bd*self.sample_per_class]
                pse_inputs, pse_targets = epoch_pse_inputs[random_idx], epoch_pse_targets[random_idx]
            pse_inputs, pse_targets = pse_inputs.cuda(), pse_targets.cuda()

            with autocast():
                pse_lan_loss, pse_etf_loss, pse_old_etf_loss, pse_lan_logits, pse_etf_logits, pse_old_etf_logits = self._forward_and_compute_loss(model, pse_inputs, pse_targets, 0, task_end, input_feature=True)
            pse_lan_preds = torch.max(pse_lan_logits[:,:task_end], dim=1)[1] if pse_lan_logits is not None else None
            pse_etf_preds = torch.max(pse_etf_logits[:,:task_end], dim=1)[1] if pse_etf_logits is not None else None
            pse_old_etf_preds = torch.max(pse_old_etf_logits[:,:task_end], dim=1)[1] if pse_old_etf_logits is not None else None

            ### back map loss
            with autocast():
                pemap_loss = model.proto2orth_loss() + model.orth2proto_loss()


            ### backward
            loss = torch.zeros([]).cuda()
            ### normal training
            if true_data:
                loss += lan_loss
                loss += etf_loss
                loss += old_etf_loss
            ### pseudo_replay training
            loss += pse_lan_loss
            loss += pse_etf_loss
            loss += pse_old_etf_loss
            ### back map loss
            loss += pemap_loss

            self.scaler.scale(loss).backward()
            self.scaler.step(optimizer)
            self.scaler.update()

            losses += loss.item()
            ### normal
            lan_losses += lan_loss.item() if lan_loss is not None else torch.zeros([]).cuda()
            etf_losses += etf_loss.item() if etf_loss is not None else torch.zeros([]).cuda()
            old_etf_losses += old_etf_loss.item() if old_etf_loss is not None else torch.zeros([]).cuda()
            lan_correct += lan_preds.eq(targets).cpu().sum() if lan_preds is not None else torch.zeros([]).cuda()
            etf_correct += etf_preds.eq(targets).cpu().sum() if etf_preds is not None else torch.zeros([]).cuda()
            convert_old_etf_preds = torch.where(old_etf_preds>=self._known_classes, self._known_classes, old_etf_preds) if old_etf_preds is not None else None
            convert_targets = torch.where(targets>=self._known_classes, self._known_classes, targets) if old_etf_preds is not None else None
            old_etf_correct += convert_old_etf_preds.eq(convert_targets).cpu().sum() if old_etf_preds is not None else torch.zeros([]).cuda()
            total += len(targets)
            old_valid_total += len(convert_targets) if convert_targets is not None else 0
            ### pseudo_replay
            pse_lan_losses += pse_lan_loss.item()
            pse_etf_losses += pse_etf_loss.item()
            pse_old_etf_losses += pse_old_etf_loss.item() if pse_old_etf_loss is not None else torch.zeros([]).cuda()
            pse_lan_correct += pse_lan_preds.eq(pse_targets).cpu().sum() if pse_lan_preds is not None else torch.zeros([]).cuda()
            pse_etf_correct += pse_etf_preds.eq(pse_targets).cpu().sum() if pse_etf_preds is not None else torch.zeros([]).cuda()
            pse_convert_old_etf_preds = torch.where(pse_old_etf_preds>=self._known_classes, self._known_classes, pse_old_etf_preds) if pse_old_etf_preds is not None else None
            pse_convert_targets = torch.where(pse_targets>=self._known_classes, self._known_classes, pse_targets) if pse_old_etf_preds is not None else None
            pse_old_etf_correct += pse_convert_old_etf_preds.eq(pse_convert_targets).cpu().sum() if pse_old_etf_preds is not None else torch.zeros([]).cuda()
            pse_total += len(pse_targets) if pse_targets is not None else 0
            pse_old_valid_total += len(pse_convert_targets) if pse_convert_targets is not None else 0
            ### back map
            back_map_losses += pemap_loss.item()
            # break

        total = 1 if total == 0 else total
        old_valid_total = 1 if old_valid_total == 0 else old_valid_total
        pse_total = 1 if pse_total == 0 else pse_total
        pse_old_valid_total = 1 if pse_old_valid_total == 0 else pse_old_valid_total
        if scheduler != None:
            scheduler.step()
        train_acc = ['LAcc', np.around(tensor2numpy(lan_correct)*100 / total, decimals=2),
                     'EAcc', np.around(tensor2numpy(etf_correct)*100 / total, decimals=2),
                     'old_EAcc', np.around(tensor2numpy(old_etf_correct)*100 / old_valid_total, decimals=2),
                     'pse_LAcc', np.around(tensor2numpy(pse_lan_correct)*100 / pse_total, decimals=2),
                     'pse_EAcc', np.around(tensor2numpy(pse_etf_correct)*100 / pse_total, decimals=2),
                     'pse_old_EAcc', np.around(tensor2numpy(pse_old_etf_correct)*100 / pse_old_valid_total, decimals=2),
                    ]
        train_loss = ['Loss', losses/len(train_loader),
                      'LCLS_Loss', lan_losses/len(train_loader),
                      'ECLS_Loss', etf_losses/len(train_loader),
                      'old_ECLS_Loss', old_etf_losses/len(train_loader),
                      'pse_LCLS_Loss', pse_lan_losses/len(train_loader),
                      'pse_ECLS_Loss', pse_etf_losses/len(train_loader),
                      'pse_old_ECLS_Loss', pse_old_etf_losses/len(train_loader),
                      'BackMap_Loss', back_map_losses/len(train_loader),]
        return model, train_acc, train_loss
    
    def _epoch_test(self, model, test_loader, ret_task_acc=False, ret_pred_target=False, task_begin=None, task_end=None, task_id=None):
        cnn_correct, cnn_task_correct, total, task_total = 0, 0, 0, 0
        cnn_pred_all, nme_pred_all, target_all, features_all = [], [], [], []
        cnn_max_scores_all, nme_max_scores_all = [], []
        model.eval()

        for _, inputs, targets in test_loader:
            inputs, targets = inputs.cuda(), targets.cuda()

            with autocast():
                logits, feature_outputs = model.forward(inputs, LCLS=True if 'LCLS' in self.eval_mode else False)
                # logits, feature_outputs = model.forward(inputs, topkcls=True if 'topk' in self.eval_mode else False, LCLS=True if 'LCLS' in self.eval_mode else False)

            if self._incre_type == 'cil':
                cnn_max_scores, cnn_preds = torch.max(torch.softmax(logits[:,:task_end], dim=-1), dim=-1)
            elif self._incre_type == 'til':
                cnn_max_scores, cnn_preds = torch.max(torch.softmax(logits[:, task_begin:task_end], dim=-1), dim=-1)
                cnn_preds = cnn_preds + task_begin
                
            if ret_pred_target:
                if self._memory_bank != None and self._apply_nme:
                    nme_pred, nme_max_scores = self._memory_bank.KNN_classify(task_begin, task_end, feature_outputs['features'])
                    nme_pred_all.append(tensor2numpy(nme_pred))
                    nme_max_scores_all.append(tensor2numpy(nme_max_scores))
                cnn_pred_all.append(tensor2numpy(cnn_preds))
                target_all.append(tensor2numpy(targets))
                features_all.append(tensor2numpy(feature_outputs['features']))
                cnn_max_scores_all.append(tensor2numpy(cnn_max_scores))
            else:
                if ret_task_acc:
                    task_data_idxs = torch.argwhere(torch.logical_and(targets>=task_begin, targets<task_end))
                    cnn_task_correct += cnn_preds[task_data_idxs].eq(targets[task_data_idxs]).cpu().sum()
                    task_total += len(task_data_idxs)
                cnn_correct += cnn_preds.eq(targets).cpu().sum()
                total += len(targets)
        
        if ret_pred_target:
            cnn_pred_all = np.concatenate(cnn_pred_all)
            nme_pred_all = np.concatenate(nme_pred_all) if len(nme_pred_all) != 0 else nme_pred_all
            cnn_max_scores_all = np.concatenate(cnn_max_scores_all)
            nme_max_scores_all = np.concatenate(nme_max_scores_all) if len(nme_max_scores_all) !=0 else nme_max_scores_all
            target_all = np.concatenate(target_all)
            features_all = np.concatenate(features_all)
            return cnn_pred_all, nme_pred_all, cnn_max_scores_all, nme_max_scores_all, target_all, features_all
        else:
            test_acc = np.around(tensor2numpy(cnn_correct)*100 / total, decimals=2)
            if ret_task_acc:
                test_task_acc = np.around(tensor2numpy(cnn_task_correct)*100 / task_total, decimals=2)
                return test_acc, test_task_acc
            else:
                return test_acc

    # Ref: https://github.com/GengDavid/SLCA/blob/main/models/base.py#L219
    def _calculate_mean_convs(self):
        assert self.class_means.shape[0] == self._known_classes
        model = self._network
        model.eval()
        # infer normal mean and cov
        dataset = self._sampler_dataset
        class_range = np.unique(dataset.targets)
        if self._cur_task == 0:
            self.radius = 0.0
        for cls_id in class_range:
            cls_data_idx = np.where(dataset.targets == cls_id)[0]
            cls_dataset = Subset(dataset, cls_data_idx)
            cls_loader = DataLoader(cls_dataset, batch_size=self._batch_size, shuffle=False, num_workers=self._num_workers)
            vectors = torch.Tensor([])
            raidus_data = torch.Tensor([])
            for _, inputs, _ in cls_loader:
                inputs = inputs.cuda()
                with torch.no_grad():
                    with autocast():
                        features = model.feature_extractor(inputs)
                        features = features.half() if HALF else features
                        if self._cur_task == 0:
                            raidus_data = torch.cat((raidus_data, model.adapter1(features).clone().detach().cpu()), dim=0)
                vectors = torch.cat((vectors, features.clone().detach().cpu()), dim=0)
            if self._cur_task == 0:
                self.radius += torch.trace(torch.cov(raidus_data.T)+torch.eye(raidus_data.shape[1])*EPSILON).cpu().item()/int(raidus_data.shape[1])
            cls_mean = torch.stack([torch.mean(vectors, dim=0)])
            cls_cov = torch.stack([torch.cov(vectors.T)+torch.eye(cls_mean.shape[1])*EPSILON])
            self.class_means = torch.cat((self.class_means, cls_mean), dim=0)
            self.class_covs = torch.cat((self.class_covs, cls_cov), dim=0)
        if self._cur_task == 0:
            self.radius = math.sqrt(self.radius/self._total_classes)

    def _get_scheduler(self, optimizer, config, max_epoch, is_init: bool):
        scheduler = None
        if is_init:
            if config.scheduler == 'multi_step':
                scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=self._init_milestones, gamma=self._init_lrate_decay)
                self._logger.info('Applying multi_step scheduler: lr_decay={}, milestone={}'.format(self._init_lrate_decay, self._init_milestones))
            elif config.scheduler == 'cos':
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=max_epoch)
                self._logger.info('Applying cos scheduler')
            elif config.scheduler == 'linear':
                scheduler = optim.lr_scheduler.LinearLR(optimizer=optimizer, start_factor=1.0, end_factor=EPSILON, total_iters=max_epoch)
                self._logger.info('Applying linear scheduler')
            elif config.scheduler is None:
                self._logger.info('Applying None scheduler!')
                scheduler = None
            else: 
                raise ValueError('Unknown scheduler: {}'.format(config.scheduler))
        else:
            if config.scheduler == 'multi_step':
                scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=config.milestones, gamma=config.lrate_decay)
                self._logger.info('Applying multi_step scheduler: lr_decay={}, milestone={}'.format(config.lrate_decay, config.milestones))
            elif config.scheduler == 'cos':
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=max_epoch)
                self._logger.info('Applying cos scheduler: T_max={}'.format(max_epoch))
            elif config.scheduler == 'linear':
                scheduler = optim.lr_scheduler.LinearLR(optimizer=optimizer, start_factor=1.0, end_factor=EPSILON, total_iters=max_epoch)
                self._logger.info('Applying linear scheduler')
            # elif config.scheduler == 'coslrs':
            #     scheduler = optim.CosineLRScheduler(optimizer, t_initial=max_epoch, decay_rate=0.1, lr_min=1e-5, warmup_t=5, warmup_lr_init=1e-6)
            elif config.scheduler is None:
                self._logger.info('Applying None scheduler!')
                scheduler = None
            else: 
                raise ValueError('No scheduler: {}'.format(config.scheduler))
        return scheduler

    def incremental_train(self):
        self._logger.info('-'*10 + ' Learning on task {}: {}-{} '.format(self._cur_task, self._known_classes, self._total_classes-1) + '-'*10)
        if self._cur_task==0:
            oth_params = {'params': [p for n, p in self._network.named_parameters() if ('feature_extractor' not in n) and (p.requires_grad)]}
            if hasattr(self, 'peft'):
                self._network.freeze_FE()
                base_params = {'params': self.peft.parameters(), 'lr': self._init_lrate if self._cur_task==0 else self._config.lrate}
                # base_params = {'params': self.peft.parameters(), 'lr': self._config.fe_lrscale_firstepoch*self._init_lrate if self._cur_task==0 else self._config.fe_lrscale_firstepoch*self._config.lrate}
            else:
                self._network.activate_FE()
                base_params = {'params': self._network.feature_extractor.parameters(), 'lr': self._config.fe_lrscale_firstepoch*self._init_lrate if self._cur_task==0 else self._config.fe_lrscale_firstepoch*self._config.lrate}
            params = [base_params, oth_params]
            if hasattr(self, 'peft'):
                pass
                for name, param in self._network.named_parameters():
                    if 'feature_extractor.visual.conv1' in name:
                        param.requires_grad = True
                params.append({'params': self._network.feature_extractor.visual.conv1.parameters(), 'lr': self._config.fe_lrscale_firstepoch*self._init_lrate if self._cur_task==0 else self._config.fe_lrscale_firstepoch*self._config.lrate})
        else:
            self._network.freeze_FE()
            if hasattr(self, 'peft'):
                for name, param in self.peft.named_parameters():
                    param.requires_grad = False
            params = filter(lambda p: p.requires_grad, self._network.parameters())
        if HALF:
            self._network = self._network.half()
            for param in self._network.parameters():
                if param.requires_grad:
                    param.data = param.data.float()
        optimizer = self._get_optimizer(params, self._config, self._cur_task==0)
        if self._cur_task == 0:
            epochs = self._init_epochs
        else:
            epochs = self._epochs + int(self._cur_task * self._epochs * 0.0 + 0.5)
        scheduler = self._get_scheduler(optimizer, self._config, epochs, self._cur_task==0)
        self._calculate_mean_convs()
        self._network = self._train_model(self._network, self._train_loader, self._test_loader, optimizer, scheduler, task_id=self._cur_task, epochs=epochs, true_data=True, sync_data=False)
        if self._cur_task == 0:
            self.class_means = self.class_means[:self._known_classes]
            self.class_covs = self.class_covs[:self._known_classes]
            self._calculate_mean_convs()
        # stage2: only pseudo replay
        self._network.freeze_FE()
        s2_epoch = self._config.stage2_epoch
        optimizer = self._get_optimizer(filter(lambda p: p.requires_grad, self._network.parameters()), self._config, self._cur_task==0)
        scheduler = self._get_scheduler(optimizer, self._config, s2_epoch, self._cur_task==0)
        known = self._known_classes
        self._known_classes = self._total_classes
        self._network = self._train_model(self._network, self._train_loader, self._test_loader, optimizer, scheduler, task_id=self._cur_task, epochs=s2_epoch, true_data=False, sync_data=False)
        self._network.freeze_FE()
        self._known_classes = known

    def _train_model(self, model, train_loader, test_loader, optimizer, scheduler, task_id=None, epochs=100, note='', true_data=True, sync_data=True):
        task_begin = sum(self._increment_steps[:task_id])
        task_end = task_begin + self._increment_steps[task_id]
        if note != '':
            note += '_'

        self.scaler = GradScaler()

        for epoch in range(epochs):
            model, train_acc, train_losses = self._epoch_train(model, train_loader, optimizer, scheduler,
                                task_begin=task_begin, task_end=task_end, task_id=task_id, true_data=true_data, sync_data=sync_data)
            # update record_dict
            record_dict = {}

            info = ('Task {}, Epoch {}/{} => '.format(task_id, epoch+1, epochs) + 
                ('{} {:.3f}, '* int(len(train_losses)/2)).format(*train_losses))
            for i in range(int(len(train_losses)/2)):
                record_dict['Task{}_{}'.format(task_id, note)+train_losses[i*2]] = train_losses[i*2+1]
            
            if train_acc is not None:
                for i in range(int(len(train_acc)/2)):
                    record_dict['Task{}_{}'.format(task_id, note)+train_acc[i*2]] = train_acc[i*2+1]
                info = info + ('{} {:.2f}, '* int(len(train_acc)/2)).format(*train_acc)          
            
            if self._test_per_epoch or epoch == epochs-1:
                with torch.no_grad():
                    self.eval_mode = ['LCLS']
                    lcls_test_acc, lcls_task_test_acc = self._epoch_test(model, test_loader, ret_task_acc=True,
                                                        task_begin=task_begin, task_end=task_end, task_id=task_id)
                    self.eval_mode = ['ECLS']
                    ecls_test_acc, ecls_task_test_acc = self._epoch_test(model, test_loader, ret_task_acc=True,
                                                        task_begin=task_begin, task_end=task_end, task_id=task_id)
                
                record_dict['Task{}_{}LCLS_Test_Acc(inner task)'.format(task_id, note)] = lcls_task_test_acc
                record_dict['Task{}_{}ECLS_Test_Acc(inner task)'.format(task_id, note)] = ecls_task_test_acc
                info = info + 'Task{}_LCLS_Test_accy {:.2f}, '.format(task_id, lcls_task_test_acc) + ' Task{}_ECLS_Test_accy {:.2f}, '.format(task_id, ecls_task_test_acc)
                if self._incre_type == 'cil': # only show epoch test acc in cil, because epoch test acc is worth nothing in til
                    record_dict['Task{}_{}LCLS_Test_Acc'.format(task_id, note)] = lcls_test_acc
                    record_dict['Task{}_{}ECLS_Test_Acc'.format(task_id, note)] = ecls_test_acc
                    info = info + 'LCLS_Test_accy {:.2f}'.format(lcls_test_acc) + ' ECLS_Test_accy {:.2f}'.format(ecls_test_acc)

            self._logger.info(info)
            self._logger.visual_log('train', record_dict, step=epoch)
        
        return model

    def eval_task(self):
        self.eval_mode = self._config.infer_eval_mode
        self._logger.info('eval by {}'.format(str(self.eval_mode)))
        super().eval_task()

    def after_task(self):
        self._network.after_train()
        super().after_task()

    def save_checkpoint(self, filename, model, task_id):
        save_path = join(self._logdir, filename)
        if self._memory_bank is None:
            memory_class_means = None
        else:
            memory_class_means = self._memory_bank.get_class_means()
        if isinstance(model, nn.DataParallel):
            model = model.module
        save_dict = {'state_dict': model.state_dict(), 'config':self._config.get_parameters_dict(),
                'task_id': task_id, 'memory_class_means':memory_class_means,
                'class_means':self.class_means, 'class_covs':self.class_covs, 'radius':self.radius}
        torch.save(save_dict, save_path)
        self._logger.info('checkpoint saved at: {}'.format(save_path))
    