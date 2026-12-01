import torch
from torch import nn
from torch.nn import functional as F


def variance(raw):
    return F.softplus(raw) + 0.01


def gaussian_sample(mean, var, scale):
    if not scale:
        return mean
    return mean + scale * var.sqrt() * torch.randn_like(mean)


class ViewEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, var_dim, dropout):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mean = nn.Linear(hidden_dim, latent_dim)
        self.log_variance = nn.Linear(hidden_dim, var_dim)
        nn.init.zeros_(self.log_variance.weight)
        nn.init.zeros_(self.log_variance.bias)

    def forward(self, data):
        h = self.backbone(data)
        return self.mean(h), variance(self.log_variance(h))


class LGIMVML(nn.Module):
    def __init__(self, input_dims, num_labels):
        super().__init__()
        self.latent_dim = 64
        self.variance_groups = 4
        self.group_width = self.latent_dim // self.variance_groups
        self.num_labels = num_labels
        self.sample_scale = 0.15
        self.feature_drop = 0.1
        self.residual = 0.15
        hidden_dim = 160

        self.encoders = nn.ModuleList(
            ViewEncoder(dim, hidden_dim, self.latent_dim, self.variance_groups, 0.1)
            for dim in input_dims
        )
        self.decoders = nn.ModuleList(nn.Linear(self.latent_dim, dim) for dim in input_dims)
        self.label_embeddings = nn.Parameter(torch.eye(num_labels))
        self.prototype_mean = nn.Sequential(
            nn.Linear(num_labels, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, self.latent_dim)
        )
        self.prototype_var = nn.Sequential(
            nn.Linear(num_labels, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, self.variance_groups)
        )
        nn.init.zeros_(self.prototype_var[-1].weight)
        nn.init.zeros_(self.prototype_var[-1].bias)
        self.neutral_classifier = nn.Linear(self.latent_dim, num_labels)
        self.classifier = nn.Linear(self.latent_dim, num_labels)

    @torch.no_grad()
    def initialize_prior(self, label_prior):
        prior = torch.as_tensor(label_prior, device=self.classifier.bias.device, dtype=torch.float32)
        bias = torch.logit(prior.clamp(1e-4, 1 - 1e-4))
        self.classifier.bias.copy_(bias)
        self.neutral_classifier.bias.copy_(bias)

    def _prototypes(self):
        mean = self.prototype_mean(self.label_embeddings)
        var = variance(self.prototype_var(self.label_embeddings))
        return mean, var

    def _coordinate_variance(self, var):
        return var.repeat_interleave(self.group_width, dim=-1)

    def _conditional_logits(self, evidence, precision, prototype, prototype_var, scale):
        label_precision = prototype_var.reciprocal()
        weight = self.classifier.weight
        weight_groups = weight.reshape(-1, self.variance_groups, self.group_width)
        evidence_groups = evidence.reshape(-1, self.variance_groups, self.group_width)
        prototype_groups = prototype.reshape_as(weight_groups)
        posterior_precision = precision.unsqueeze(1) + label_precision.unsqueeze(0)
        projected_evidence = torch.einsum("ngd,cgd->ncg", evidence_groups, weight_groups)
        projected_prior = (prototype_groups * weight_groups).sum(-1) * label_precision
        mean = ((projected_evidence + projected_prior) / posterior_precision).sum(-1)
        logit_var = (weight_groups.square().sum(-1) / posterior_precision).sum(-1) if scale else None
        logits = gaussian_sample(mean, logit_var, scale) + self.classifier.bias
        view_mean = evidence / self._coordinate_variance(precision).clamp_min(1e-8)
        return logits + self.residual * F.linear(view_mean, self.neutral_classifier.weight)

    def _late_fusion(self, logits, branch_mask):
        probabilities = logits.float().sigmoid()
        decisiveness = probabilities.square() + (1 - probabilities).square()
        scores = decisiveness.mean(-1) * 5
        scores = scores + F.one_hot(
            torch.zeros(len(scores), device=scores.device, dtype=torch.long), scores.shape[1],
        ).to(scores.dtype)
        weights = scores.masked_fill(~branch_mask, -torch.inf).softmax(-1)
        probability = (weights.unsqueeze(-1) * probabilities).sum(1)
        return torch.logit(probability.clamp(1e-6, 1 - 1e-6))

    def forward(self, views, view_mask, *, auxiliary=False):
        view_mask = view_mask.bool()
        scale = self.sample_scale if self.training else 0.0
        prototypes, prototype_var = self._prototypes()
        batch = view_mask.shape[0]
        means, variances, indices, sampled, recon = [], [], [], [], []
        for v, (view, encoder, decoder) in enumerate(zip(views, self.encoders, self.decoders, strict=True)):
            idx = view_mask[:, v].nonzero(as_tuple=True)[0]
            clean = view.index_select(0, idx)
            data = F.dropout(clean, self.feature_drop, self.training)
            mu, var = encoder(data)
            indices.append(idx)
            means.append(mu.new_zeros((batch, self.latent_dim)).index_copy(0, idx, mu))
            variances.append(var.new_ones((batch, var.shape[-1])).index_copy(0, idx, var))
            if auxiliary:
                z = gaussian_sample(mu, self._coordinate_variance(var), scale)
                sampled.append(z)
                recon.append(decoder(z))

        mean = torch.stack(means, dim=1)
        var = torch.stack(variances, dim=1)
        precision = torch.where(view_mask.unsqueeze(-1), var.reciprocal(), 0.0)
        evidence = mean * self._coordinate_variance(precision)
        joint_precision = precision.sum(1)
        joint_evidence = evidence.sum(1)
        joint_var = (1 + joint_precision).reciprocal()
        joint_mean = joint_evidence * self._coordinate_variance(joint_var)
        branch_mask = F.pad(view_mask, (1, 0), value=True)
        packed_evidence = torch.cat(
            [joint_evidence] + [evidence[idx, v] for v, idx in enumerate(indices)]
        )
        packed_precision = torch.cat(
            [joint_precision] + [precision[idx, v] for v, idx in enumerate(indices)]
        )
        packed_logits = self._conditional_logits(
            packed_evidence, packed_precision, prototypes, prototype_var, scale,
        )
        early = packed_logits[:batch]
        view_logits = [
            early.new_zeros((batch, self.num_labels)).index_copy(0, idx, logits)
            for idx, logits in zip(indices, packed_logits[batch:].split([len(idx) for idx in indices]))
        ]
        all_logits = torch.stack([early, *view_logits], dim=1)
        output = {"logits": self._late_fusion(all_logits, branch_mask), "early_logits": early}
        if auxiliary:
            neutral_views = torch.stack([
                early.new_zeros((batch, self.num_labels)).index_copy(
                    0, idx, self.neutral_classifier(z).to(early.dtype)
                )
                for idx, z in zip(indices, sampled)
            ], dim=1)
            joint_sample = gaussian_sample(joint_mean, self._coordinate_variance(joint_var), scale)
            output.update(
                branch_logits=all_logits, view_mask=view_mask, branch_mask=branch_mask,
                neutral_logits=self.neutral_classifier(joint_sample), neutral_views=neutral_views,
                z_sample=joint_sample, joint_mean=joint_mean, joint_var=self._coordinate_variance(joint_var),
                view_mean=mean, view_var=self._coordinate_variance(var),
                prototypes=gaussian_sample(prototypes, self._coordinate_variance(prototype_var), scale),
                reconstructions=recon, view_indices=indices,
            )
        return output
