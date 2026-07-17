"""Point-cloud Dynamic Token Morphing (DTM).

The model turns a point cloud ``[B, N, 3]`` into local geometric tokens, masks
whole local regions, and predicts dynamically-morphed targets.  It intentionally
uses only PyTorch so it runs on Windows without CUDA point-ops extensions.
"""
import copy
import torch
from torch import nn
import torch.nn.functional as F


def index_points(points, index):
    """Gather points; points: [B,N,C], index: [B,...]."""
    b = points.shape[0]
    batch = torch.arange(b, device=points.device).view(b, *([1] * (index.ndim - 1)))
    return points[batch, index]


def farthest_point_sample(xyz, npoint):
    """Pure PyTorch FPS. Suitable for research prototyping and small local runs."""
    b, n, _ = xyz.shape
    npoint = min(npoint, n)
    centroids = torch.empty(b, npoint, dtype=torch.long, device=xyz.device)
    distance = torch.full((b, n), float('inf'), device=xyz.device)
    farthest = torch.randint(n, (b,), device=xyz.device)
    batch = torch.arange(b, device=xyz.device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch, farthest].unsqueeze(1)
        distance = torch.minimum(distance, ((xyz - centroid) ** 2).sum(-1))
        farthest = distance.max(-1).indices
    return centroids


class PointTokenizer(nn.Module):
    def __init__(self, num_groups, group_size, embed_dim):
        super().__init__()
        self.num_groups, self.group_size = num_groups, group_size
        self.local_encoder = nn.Sequential(
            nn.Conv2d(3, embed_dim // 2, 1), nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim, 1), nn.GELU())
        self.position = nn.Sequential(nn.Linear(3, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim))

    def forward(self, points, centers_idx=None):
        # Student and teacher must use identical centres: otherwise token i does
        # not describe the same local region in the two branches.
        centers_idx = farthest_point_sample(points, self.num_groups) if centers_idx is None else centers_idx
        centers = index_points(points, centers_idx)
        dist = torch.cdist(centers, points)
        neighbors = dist.topk(min(self.group_size, points.shape[1]), largest=False).indices
        grouped = index_points(points, neighbors) - centers.unsqueeze(2)
        local = self.local_encoder(grouped.permute(0, 3, 1, 2)).amax(-1).transpose(1, 2)
        return local + self.position(centers), centers, centers_idx


class PointDTMEncoder(nn.Module):
    def __init__(self, num_groups=64, group_size=32, embed_dim=256, depth=6, heads=8, drop=0.0):
        super().__init__()
        self.tokenizer = PointTokenizer(num_groups, group_size, embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        layer = nn.TransformerEncoderLayer(embed_dim, heads, embed_dim * 4, drop, batch_first=True,
                                           activation='gelu', norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, nn.LayerNorm(embed_dim))
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.mask_token, std=.02)

    def forward_tokens(self, points, mask=None, centers_idx=None):
        tokens, centers, centers_idx = self.tokenizer(points, centers_idx)
        if mask is not None:
            tokens = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(tokens), tokens)
        return self.norm(self.blocks(tokens)), centers, centers_idx


class PointDTM(nn.Module):
    """Self-supervised point DTM with geometry-aware token morphing targets."""
    def __init__(self, num_groups=64, group_size=32, embed_dim=256, depth=6, heads=8,
                 target_dim=256, morph_k=8):
        super().__init__()
        self.encoder = PointDTMEncoder(num_groups, group_size, embed_dim, depth, heads)
        self.predictor = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, target_dim))
        # A stop-gradient branch must be meaningful.  Unlike the old fixed
        # random target head, this teacher starts from the student and tracks it
        # with EMA after every optimizer step.
        self.teacher_encoder = copy.deepcopy(self.encoder)
        self.teacher_projector = copy.deepcopy(self.predictor)
        for module in (self.teacher_encoder, self.teacher_projector):
            module.requires_grad_(False)
        self.num_groups, self.morph_k = num_groups, morph_k

    @torch.no_grad()
    def update_teacher(self, momentum):
        """EMA update; call after the student optimizer step."""
        if not 0.0 <= momentum < 1.0:
            raise ValueError('teacher momentum must be in [0, 1)')
        for student, teacher in ((self.encoder, self.teacher_encoder), (self.predictor, self.teacher_projector)):
            for s, t in zip(student.parameters(), teacher.parameters()):
                t.mul_(momentum).add_(s, alpha=1.0 - momentum)

    def morph_targets(self, tokens, centers, morph_k=None):
        """Aggregate contextually similar spatial neighbours (the 3-D DTM operation)."""
        k = min(self.morph_k if morph_k is None else morph_k, centers.shape[1])
        neighbours = torch.cdist(centers, centers).topk(k, largest=False).indices
        nearby = index_points(tokens, neighbours)
        query = F.normalize(tokens, dim=-1).unsqueeze(2)
        weights = (query * F.normalize(nearby, dim=-1)).sum(-1).softmax(-1)
        return (weights.unsqueeze(-1) * nearby).sum(2)

    def forward(self, points, mask=None, return_tokens=False, morph_k=None):
        if mask is None:
            mask = torch.zeros(points.shape[:1] + (self.num_groups,), dtype=torch.bool, device=points.device)
        # Sample FPS once and share it with the teacher, preserving point-region
        # correspondence for the masked-token regression target.
        center_indices = farthest_point_sample(points, self.num_groups)
        encoded, centers, center_indices = self.encoder.forward_tokens(points, mask, center_indices)
        pred = self.predictor(encoded)
        if return_tokens:
            return pred, encoded, centers
        with torch.no_grad():
            target_tokens, target_centers, _ = self.teacher_encoder.forward_tokens(points, None, center_indices)
            target = self.teacher_projector(self.morph_targets(target_tokens, target_centers, morph_k))
        return pred, target, mask

    def masked_loss(self, points, mask, morph_k=None):
        prediction, target, mask = self(points, mask, morph_k=morph_k)
        return F.smooth_l1_loss(prediction[mask], target[mask])


class PointDTMClassifier(nn.Module):
    def __init__(self, num_classes=40, **encoder_kwargs):
        super().__init__()
        self.encoder = PointDTMEncoder(**encoder_kwargs)
        dim = encoder_kwargs.get('embed_dim', 256)
        self.head = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim), nn.GELU(), nn.Dropout(.3), nn.Linear(dim, num_classes))

    def forward(self, points):
        tokens, _, _ = self.encoder.forward_tokens(points)
        return self.head(torch.cat([tokens.mean(1), tokens.amax(1)], -1))


class PointDTMSemanticSegmenter(nn.Module):
    """Per-point head; group features are interpolated back using inverse distance."""
    def __init__(self, num_classes, **encoder_kwargs):
        super().__init__()
        self.encoder = PointDTMEncoder(**encoder_kwargs)
        dim = encoder_kwargs.get('embed_dim', 256)
        self.head = nn.Sequential(nn.Linear(dim + 3, dim), nn.GELU(), nn.Linear(dim, num_classes))

    def forward(self, points):
        tokens, centers, _ = self.encoder.forward_tokens(points)
        d = torch.cdist(points, centers).clamp_min(1e-6)
        w = (1 / d).softmax(-1)
        point_features = w @ tokens
        return self.head(torch.cat([point_features, points], -1))
