"""Analytical trainable counts for current fusion configs, including bias and LayerNorm.

Used only to report older runs that predate explicit fusion-parameter metadata.
Runtime tests check these formulas against actual modules.
"""
def fusion_parameter_count(model_config):
    if model_config['NAME'] != 'BackboneWithFusion':
        return 0
    cfg=model_config.get('fusion',{})
    kind=cfg.get('type')
    from utils.local_fusion_data import N_ATTRIBUTES as A, LEARNED_WIDTH as width, SENSORS
    if cfg.get('out_radiometric',width)!=width:
        return None
    ctx=len(SENSORS)*width+len(SENSORS)  # pooled features + availability flags
    gate=(2*width+1)*width+1  # Linear(2W,W) + residual scale
    def norm(n):  # LayerNorm weight + bias; skipped for a single input channel
        return 2*n if n>1 else 0
    def kan(n):
        return norm(n) + n*int(cfg.get('num_grids',4))*width + (n+1)*width
    def mlp(n,h):
        return norm(n) + (n+width)*h + (n+1)*width
    if kind=='none':
        return 0
    if kind=='fastkan':
        return 3*kan(A)+(kan(ctx)+gate if cfg.get('use_context',True) else 0)
    encoder=3*mlp(A,int(cfg.get('encoder_hidden',5)))
    if kind=='mlp':
        return encoder+mlp(ctx,int(cfg.get('context_hidden',8)))+gate
    if kind=='attention':
        return encoder+gate+4*width+4*width*width+4*width+(2*width+1)*int(cfg.get('feedforward_hidden',17))+width
    return None
