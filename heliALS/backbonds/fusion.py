"""Coordinate normalization shared by the fusion modules."""


def unit_sphere_normalize(xyz):
    """
    Normalize point cloud to unit sphere.
    xyz: (B, N, 3) → (B, N, 3)
    """
    centroid = xyz.mean(dim=1, keepdim=True)
    centered = xyz - centroid
    max_dist = centered.norm(dim=-1, keepdim=True)
    max_dist = max_dist.max(dim=1, keepdim=True).values
    max_dist = max_dist.clamp(min=1e-8)
    return centered / max_dist
