import torch
from torch import nn
from torch.nn import functional as F


class LGIMVMLLoss(nn.Module):
    def __init__(self, num_labels):
        super().__init__()
        self.register_buffer("positive_weight", torch.full((num_labels,), 1.75, dtype=torch.float32))

    def _classification(self, logits, target, mask):
        logits = logits.float()
        loss = F.binary_cross_entropy_with_logits(
            logits, target.expand_as(logits), pos_weight=self.positive_weight, reduction="none",
        )
        return torch.where(mask, loss, 0.0).sum() / mask.sum().clamp_min(1)

    def _semantic_alignment(self, outputs, targets, label_mask):
        sample = F.normalize(outputs["z_sample"].float(), dim=-1)
        prototypes = F.normalize(outputs["prototypes"].float(), dim=-1)
        similarity = (sample @ prototypes.T) / 0.1
        return self._observed_softmax(similarity, targets, label_mask)

    @staticmethod
    def _observed_softmax(scores, targets, label_mask):
        normalizer = scores.masked_fill(~label_mask, -1e4).logsumexp(-1, keepdim=True)
        positive = targets.bool() & label_mask
        return torch.where(positive, normalizer - scores, 0.0).sum() / positive.sum().clamp_min(1)

    def forward(self, outputs, views, view_mask, targets, label_mask):
        label_mask = label_mask.bool()
        view_mask = view_mask.bool()
        clean = torch.where(label_mask, targets, 0.0).float()
        loss = self._classification(outputs["logits"], clean, label_mask)
        loss = loss + 0.045 * self._observed_softmax(outputs["logits"].float(), clean, label_mask)

        observed_view_labels = view_mask.unsqueeze(-1) & label_mask.unsqueeze(1)
        neutral = self._classification(outputs["neutral_views"], clean.unsqueeze(1), observed_view_labels)
        branches = self._classification(
            outputs["branch_logits"][:, 1:], clean.unsqueeze(1), observed_view_labels,
        )
        early = self._classification(outputs["early_logits"], clean, label_mask)
        loss = loss + 0.55 * (neutral + 0.5 * (early + branches))
        loss = loss + 0.006 * self._semantic_alignment(outputs, clean, label_mask)

        view_var = outputs["view_var"].float()
        joint_var = outputs["joint_var"].float().unsqueeze(1)
        delta = outputs["joint_mean"].float().unsqueeze(1) - outputs["view_mean"].float()
        feature_kl = 0.5 * ((view_var.log() - joint_var.log()) + (joint_var + delta.square()) / view_var - 1)
        consistency = torch.where(view_mask, feature_kl.mean(-1), 0.0).sum() / view_mask.sum().clamp_min(1)
        loss = loss + 0.018 * consistency

        reconstruction = loss.new_zeros(())
        for source, predicted, idx in zip(views, outputs["reconstructions"], outputs["view_indices"], strict=True):
            squared_error = (predicted.float() - source.index_select(0, idx).float()).square()
            reconstruction = reconstruction + squared_error.mean(-1).sum()
        loss = loss + 0.025 * reconstruction / view_mask.sum().clamp_min(1)

        joint = outputs["neutral_logits"].float().unsqueeze(1)
        single = outputs["neutral_views"].float()
        prediction_kl = joint.sigmoid() * (joint - single) + F.softplus(single) - F.softplus(joint)
        prediction_kl = torch.where(view_mask, prediction_kl.mean(-1), 0.0).sum() / view_mask.sum().clamp_min(1)
        return loss + 0.04 * prediction_kl
