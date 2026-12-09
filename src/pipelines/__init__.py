import hydra
from omegaconf import OmegaConf

def get_steps(cfg):
    """Pipeline = ordered list of {name, fn, inputs, outputs}. From `pipeline.steps` (YAML) or `pipeline.builder` (python)."""
    p = cfg.pipeline
    if p.get("builder"): return hydra.utils.get_method(p.builder)(cfg)
    return [OmegaConf.to_container(s) for s in p.steps]
