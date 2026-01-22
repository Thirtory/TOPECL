import torch
import torch.nn as nn
from torch.nn import functional as F
import random
import numpy as np
import math
import copy


# Ref: https://github.com/isCDX2/DYSON/tree/master/DYSON
def generate_random_orthogonal_matrix(feat_in, num_classes):
    rand_mat = np.random.random(size=(feat_in, num_classes))
    orth_vec, _ = np.linalg.qr(rand_mat)
    orth_vec = torch.tensor(orth_vec).float()
    assert torch.allclose(torch.matmul(orth_vec.T, orth_vec), torch.eye(num_classes), atol=1.e-7), \
        "The max irregular value is : {}".format(
            torch.max(torch.abs(torch.matmul(orth_vec.T, orth_vec) - torch.eye(num_classes))))
    return orth_vec


def get_orth(feature_dim, classes):
    attempt_cnt = 0
    while attempt_cnt < 10:
        try:
            orth_vec = generate_random_orthogonal_matrix(feature_dim, classes)
            break
        except Exception as e:
            attempt_cnt += 1
    if attempt_cnt == 10:
        raise Exception("Failed to generate random orthogonal matrix")
    return orth_vec
    i_nc_nc = torch.eye(classes)
    one_nc_nc: torch.Tensor = torch.mul(torch.ones(classes, classes), (1 / classes))
    etf_vec = torch.mul(torch.matmul(orth_vec, i_nc_nc - one_nc_nc),
                        math.sqrt(classes / (classes - 1)))
    etf_rect = torch.ones((1, classes), dtype=torch.float32)  # the length of etf point
    return etf_vec


class Mlp(nn.Module):
    def __init__(self, feature_dim, hidden_feature_dim=256, is_residual=False, num_hidden_block=0, non_linear=nn.ReLU()) -> None:
        super().__init__()
        self.is_residual = is_residual
        self.linear1 = nn.Linear(feature_dim, hidden_feature_dim)
        self.non_linear = non_linear
        self.hidden_blocks = nn.ModuleList([nn.Sequential(
            nn.Linear(hidden_feature_dim, hidden_feature_dim),
            self.non_linear
        ) for _ in range(num_hidden_block)])
        self.linear2 = nn.Linear(hidden_feature_dim, feature_dim)
        self._init_weights()
    
    def _init_weights(self):
        self.linear1.reset_parameters()
        for block in self.hidden_blocks:
            block[0].reset_parameters()
        self.linear2.reset_parameters()

    def forward(self, input):
        x = self.forward_down(input)
        x = self.forward_up(x)
        return x + input if self.is_residual else x
        # x = input
        # x = self.linear1(x)
        # x = self.non_linear(x)
        # for block in self.hidden_blocks:
        #     x = block(x)
        # x = self.linear2(x)
        # return x + input if self.is_residual else x
    
    def forward_down(self, input):
        x = input
        x = self.linear1(x)
        x = self.non_linear(x)
        for block in self.hidden_blocks:
            x = block(x)
        return x
    
    def forward_up(self, x):
        x = self.linear2(x)
        return x


class TOPECLNet(nn.Module):
    def __init__(self, logger, feature_extractor: nn.Module, fix_proto=True, mlp1_dim=512, mlp2_dim=64) -> None:
        super().__init__()
        self.logger = logger
        self.feature_extractor = feature_extractor
        # fdim = self.feature_extractor.feature_dim
        fdim = 512
        self.adapter1 = Mlp(fdim, hidden_feature_dim=mlp1_dim, is_residual=True, num_hidden_block=0, non_linear=nn.RReLU())
        self.adapter2 = Mlp(fdim, hidden_feature_dim=mlp2_dim, is_residual=False, num_hidden_block=0, non_linear=nn.RReLU())
        self.old_adapter2 = None
        self.adapter2_rev = copy.deepcopy(self.adapter2)
        self.logit_scale_textemb = nn.Parameter(torch.ones([]) * np.log(1 / 0.07), requires_grad=True)
        self.logit_scale_etf = nn.Parameter(torch.ones([]) * np.log(1 / 0.07), requires_grad=True)
        
        self.ori_textemb = None
        self.proto_textemb = None
        self.fix_proto = fix_proto
        self.textemb_keep_rate = 1.0
        self.proto_orth = nn.Parameter(get_orth(fdim, fdim), requires_grad=False) # make max_classes==feature_dim
        self.proto_orth = None
        self.old_proto_orth = nn.Parameter(get_orth(fdim, fdim), requires_grad=False) # make max_classes==feature_dim
        self.old_proto_orth = None

        self.knowncls = 0

        if self.feature_extractor.feature_dim != fdim:
            self.adapter1 = nn.Sequential(nn.Linear(self.feature_extractor.feature_dim, fdim), self.adapter1)

        self.activate_adapt()

    def freeze_FE(self):
        for n, p in self.feature_extractor.named_parameters():
            p.requires_grad = False
        self.feature_extractor.eval()

    def activate_FE(self):
        for n, p in self.feature_extractor.named_parameters():
            p.requires_grad = True
        self.feature_extractor.train()
        
    def freeze_adapt(self):
        for n, p in self.adapter1.named_parameters():
            p.requires_grad = False
        for n, p in self.adapter2.named_parameters():
            p.requires_grad = False
        for n, p in self.adapter2_rev.named_parameters():
            p.requires_grad = False
        self.adapter1.eval()
        self.adapter2.eval()
        self.adapter2_rev.eval()

    def activate_adapt(self):
        for n, p in self.adapter1.named_parameters():
            p.requires_grad = True
        for n, p in self.adapter2.named_parameters():
            p.requires_grad = True
        for n, p in self.adapter2_rev.named_parameters():
            p.requires_grad = True
        self.adapter1.train()
        self.adapter2.train()
        self.adapter2_rev.train()

    def before_train(self):
        pass

    def after_train(self):
        pass

    def update_proto(self, textemb):
        if self.ori_textemb is None:
            self.ori_textemb = textemb
            self.ori_textemb.requires_grad = False
            self.proto_textemb = nn.Parameter(textemb.clone().detach(), requires_grad=True)
            # self.proto_textemb = nn.Parameter(torch.rand_like(textemb), requires_grad=True)
        else:
            self.ori_textemb = torch.cat([self.ori_textemb, textemb], dim=0)
            self.ori_textemb.requires_grad = False
            tmp = nn.Parameter(self.ori_textemb.clone().detach(), requires_grad=True)
            tmp.data[:self.knowncls] = self.proto_textemb.data
            ori_sim = self.logit_scale_textemb.cuda().exp() * F.normalize(textemb, p=2, dim=1) @ F.normalize(self.ori_textemb[:self.knowncls], p=2, dim=1).T
            tmp.data[self.knowncls:] = self.textemb_keep_rate * (textemb) + (1-self.textemb_keep_rate) * (torch.softmax(ori_sim, dim=1) @ F.normalize(tmp.data[:self.knowncls], p=2, dim=1))
            # tmp.data[self.knowncls:] = torch.rand_like(textemb)
            del self.proto_textemb
            self.proto_textemb = tmp
        if self.knowncls != 0:
            self.old_adapter2 = copy.deepcopy(self.adapter2)
            for n, p in self.old_adapter2.named_parameters():
                p.requires_grad = False
        self.knowncls += textemb.size(0)
        self.append_proto_scale = 4
        self.old_proto_orth = copy.deepcopy(self.proto_orth)
        self.proto_orth = nn.Parameter(get_orth(self.knowncls*self.append_proto_scale, self.knowncls*self.append_proto_scale), requires_grad=False)
        self.proto_orth.requires_grad = False
        self.adapter2.linear2 = nn.Linear(self.adapter2.linear2.in_features, self.knowncls*self.append_proto_scale)
        self.adapter2_rev.linear1 = nn.Linear(self.knowncls*self.append_proto_scale, self.adapter2_rev.linear1.out_features)
        if self.fix_proto:
            self.proto_textemb.requires_grad = False

    def proto_sim_loss(self):
        ori_emb = F.normalize(self.ori_textemb.cuda(), p=2, dim=1)
        proto_emb = F.normalize(self.proto_textemb.cuda(), p=2, dim=1)
        ori_sim = ori_emb @ ori_emb.t()
        proto_sim = proto_emb @ proto_emb.t()
        # for i in range(ori_sim.shape[0]):
        #     max_sim = torch.max((ori_sim - torch.diag_embed(torch.diag(ori_sim)))[i])
        #     print(i, torch.argmax((ori_sim - torch.diag_embed(torch.diag(ori_sim)))[i]).item(), max_sim.item())
        suppose_max_similar = 0.8
        # too_similar_constraint_loss = F.mse_loss((torch.clamp(proto_sim - torch.diag_embed(torch.diag(proto_sim)), min=suppose_max_similar)-suppose_max_similar)/(1.0-suppose_max_similar), torch.zeros_like(proto_sim), reduction='mean')
        too_similar_constraint_loss = F.mse_loss((torch.clamp(proto_sim - torch.diag_embed(torch.diag(proto_sim)), min=suppose_max_similar)-suppose_max_similar)/(1.0-suppose_max_similar), torch.zeros_like(proto_sim), reduction='sum')
        # return F.mse_loss(proto_sim, ori_sim, reduction='mean')
        # return F.mse_loss(proto_sim, ori_sim, reduction='mean') + too_similar_constraint_loss
        return self.logit_scale_textemb.exp() * F.mse_loss(proto_sim, ori_sim, reduction='sum')
        # return F.mse_loss(proto_sim, ori_sim, reduction='sum') + too_similar_constraint_loss
    
    def proto2orth_loss(self):
        proto2etf = self.adapter2(self.proto_textemb.cuda())
        return F.mse_loss(F.normalize(proto2etf, p=2, dim=1), F.normalize(self.proto_orth.cuda()[:self.knowncls,:], p=2, dim=1), reduction='mean')
    
    def orth2proto_loss(self):
        orth2proto = self.orth2proto(fake_future=False)
        return F.mse_loss(F.normalize(orth2proto, p=2, dim=1), F.normalize(self.proto_textemb.cuda(), p=2, dim=1), reduction='mean')
    
    def orth2proto(self, fake_future=True):
        if fake_future:
            return self.adapter2_rev(self.proto_orth.cuda())
        else:
            return self.adapter2_rev(self.proto_orth.cuda())[:self.knowncls,:]
    
    # def proto2etfsim_loss(self):
    #     proto2etf = F.normalize(self.adapter2(self.proto_textemb.cuda()), p=2, dim=1)
    #     proto2etf_sim = proto2etf @ proto2etf.T
    #     etf = F.normalize(self.proto_orth, p=2, dim=1)
    #     etf_sim = etf @ etf.T
    #     return F.mse_loss(proto2etf_sim, etf_sim)

    def linear_textemb(self, x, noise_ratio=None):
        proto = self.proto_textemb[:self.knowncls]
        if not noise_ratio is None:
            proto = proto + noise_ratio * torch.randn_like(proto)
        return self.logit_scale_textemb.exp() * F.linear(F.normalize(x, p=2, dim=1), F.normalize(proto.to(x.device), p=2, dim=1))
    
    def linear_orth(self, x):
        return self.logit_scale_etf.exp() * F.linear(F.normalize(x, p=2, dim=1), F.normalize(self.proto_orth[:].to(x.device), p=2, dim=1))

    def old_linear_orth(self, x):
        return self.logit_scale_etf.exp() * F.linear(F.normalize(x, p=2, dim=1), F.normalize(self.old_proto_orth[:].to(x.device), p=2, dim=1))

    def forward(self, x, topkcls=False, LCLS=True):
        with torch.no_grad():
            x = self.feature_extractor(x)
        x = fea1 = self.adapter1(x)
        predict_textemb = self.linear_textemb(fea1)
        x = fea2 = self.adapter2(x)
        predict_etf = self.linear_orth(fea2)
        if topkcls:
            etf_cast = predict_etf[:,:self.knowncls]
            # the rest should be considered?
            pass
            tpk = torch.topk(etf_cast, 5, dim=1)[0]
            predict1 = torch.stack([torch.where(etf_cast[i]<tpk[i][-1], tpk[i][-1]-1000, predict_textemb[i]) for i in range(predict_textemb.size(0))], dim=0)
            tpk = torch.topk(predict_textemb, 5, dim=1)[0]
            predict2 = torch.stack([torch.where(predict_textemb[i]<tpk[i][-1], tpk[i][-1]-1000, etf_cast[i]) for i in range(etf_cast.size(0))], dim=0)
            predict = 1.0 * predict1 + 1.0 * predict2
            # predict = 0.5 * predict1 + 0.5 * predict2
        else:
            predict = predict_textemb if LCLS else predict_etf
        return predict, {'features': fea1 if LCLS else fea2}
        # return predict_etf, {'features': fea2}