"""Analytical trainable counts for current fusion configs, including bias and LayerNorm.

Used only to report older runs that predate explicit fusion-parameter metadata.
Runtime tests check these formulas against actual modules.
"""
def fusion_parameter_count(model_config):
    if model_config['NAME'] != 'BackboneWithFusion':
        return 0
    cfg=model_config.get('fusion',{})
    kind=cfg.get('type')
    width=12
    if cfg.get('out_radiometric',width)!=width:
        return None
    gate=(2*width+1)*width+1  # Linear(24,12) + residual scale
    def kan(n):
        return 2*n + n*int(cfg.get('num_grids',4))*width + (n+1)*width
    def mlp(n,h):
        return 2*n + (n+width)*h + (n+1)*width
    if kind=='none':
        return 0
    if kind=='fastkan':
        return 3*kan(4)+(kan(39)+gate if cfg.get('use_context',True) else 0)
    encoder=3*mlp(4,int(cfg.get('encoder_hidden',12)))
    if kind=='mlp':
        return encoder+mlp(39,int(cfg.get('context_hidden',37)))+gate
    if kind=='attention':
        return encoder+gate+4*width+4*width*width+4*width+(2*width+1)*int(cfg.get('feedforward_hidden',70))+width
    return None
