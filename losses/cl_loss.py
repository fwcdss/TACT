import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class NCELoss(nn.Module):
    """
    InfoNCE loss func, used for un-supervised contrastive learning.
    """
    def __init__(self, temp=0.1):
        super(NCELoss, self).__init__()
        self.temp = temp

    def forward(self, aug_embed1, aug_embed2):
        losses = 0
        batch_size = aug_embed1.shape[0]
        for i in range(batch_size):
            sample = aug_embed1[i].repeat(batch_size, 1)
            sim = torch.cosine_similarity(sample, aug_embed2)
            sim = sim / self.temp
            sim = torch.exp(sim)
            pos = sim[i]
            neg = torch.sum(sim)
            loss = torch.log(pos / neg)
            losses += loss
        return -(losses / batch_size)

# def NCELoss(aug_embed1, aug_embed2, temp=0.1):
#     losses = 0
#     batch_size = aug_embed1.shape[0]
#     for i in range(batch_size):
#         sample = aug_embed1[i].repeat(batch_size, 1)
#         sim = torch.cosine_similarity(sample, aug_embed2)
#         sim = sim / temp
#         sim = torch.exp(sim)
#         pos = sim[i]
#         neg = torch.sum(sim)
#         loss = torch.log(pos / neg)
#         losses += loss
#     return -(losses / batch_size)

class MUCLoss(nn.Module):
    """
    Triplet loss func used for multi-modal contrastive learning.
    """
    def __init__(self, mergin, reduction="mean"):
        super(MUCLoss, self).__init__()
        self.mergin = mergin
        self.reduction = reduction

    def similarity_loss(self, mod1, mod2, mod1_norm, mod2_norm):
        sim_1_2 = torch.mm(mod1, mod2.t())
        sim_2_1 = torch.mm(mod2, mod1.t())

        norm_1_2 = torch.mm(mod1_norm.unsqueeze(1), mod2_norm.unsqueeze(0))
        morm_2_1 = torch.mm(mod2_norm.unsqueeze(1), mod1_norm.unsqueeze(0))

        similarity_1_2 = sim_1_2 / torch.clamp(norm_1_2, min=1e-8)
        similarity_2_1 = sim_2_1 / torch.clamp(morm_2_1, min=1e-8)

        similarity = similarity_1_2 + similarity_2_1

        return similarity

    def forward(self, embedding):
        N = embedding[0].shape[0]
        norm = [torch.norm(emb, dim=1) for emb in embedding]
        similarity = torch.zeros((N, N), device=embedding[0].device)
        for i in range(len(embedding)-1):
            for j in range(i+1, len(embedding)):
                similarity = similarity + self.similarity_loss(embedding[i], embedding[j], norm[i], norm[j])

        diag = torch.diag(similarity)
        sim_same = diag
        # loss = similarity + self.mergin - sim_same.reshape((-1, 1))
        loss = similarity + self.mergin - sim_same.reshape((-1, 1))
        loss = loss - torch.diag_embed(torch.diag(loss))
        loss = torch.where(loss<=0, torch.zeros_like(loss), loss)
        if self.reduction == 'mean':
            # num = N * (N - 1)
            return loss.sum() / N
        else:
            return loss.sum()


class SCLLoss(nn.Module):
    """
    Loss func used for supervised contrastive learning.
    """
    def __init__(self, temp=0.1, sampled_neg_num=None):
        super(SCLLoss, self).__init__()
        self.temp = temp
        self.sampled_neg_num = sampled_neg_num

    def forward(self, input, target):
        pos_indices = torch.where(target==1)[0]
        neg_indices = torch.where(target==0)[0]
        if self.sampled_neg_num is not None:
            neg_indices = neg_indices[:self.sampled_neg_num]

        pos_embedding = input[pos_indices]
        neg_embedding = input[neg_indices]
        pos_sim = torch.mm(pos_embedding, pos_embedding.t())
        pos_sim = torch.triu(pos_sim, diagonal=1)
        indices = torch.nonzero(pos_sim, as_tuple=True)
        pos_sim = pos_sim[indices]
        pos_sim = pos_sim / torch.sum(pos_sim)

        pos_neg_sim = torch.mm(pos_embedding, neg_embedding.t())
        pos_neg_sim = pos_neg_sim / torch.sum(pos_neg_sim)

        pos_sim = pos_sim / self.temp
        pos_sim = torch.exp(pos_sim)
        pos_neg_sim = pos_neg_sim / self.temp
        pos_neg_sim = torch.exp(pos_neg_sim)
        pos_neg_sim_sum = torch.sum(pos_neg_sim)
        pos_sim = pos_sim / (pos_sim + pos_neg_sim_sum)

        pos_sim = torch.log(pos_sim)
        loss = torch.sum(pos_sim) / len(pos_sim)

        return -loss
