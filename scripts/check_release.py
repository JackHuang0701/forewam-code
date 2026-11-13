"""CPU source checks without model downloads or GPU imports."""
import ast
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

root = Path(__file__).resolve().parents[1]
for folder in ['src', 'scripts']:
    for path in (root / folder).rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
with (root / 'pyproject.toml').open('rb') as handle:
    assert tomllib.load(handle)['project']['name'] == 'forewam'
with initialize_config_dir(config_dir=str(root / 'configs'), version_base='1.3'):
    for name in ['forewam']:
        cfg = compose(config_name=name)
        OmegaConf.to_container(cfg, resolve=True)
        assert cfg.model.model_family == 'wan21_t2v_1_3b'
        assert cfg.model.action_dit_config.num_layers == 1
        assert list(cfg.model.action_video_layer_indices) == [29]
        assert cfg.model.action_reads_future_video_kv
        assert cfg.model.registers.slot_order == 'CRFD'
        assert cfg.model.lam_distill.teacher_input_mode == 'image_only'
        assert cfg.model.lam_distill.teacher_mode == 'offline_cache'
print('PASS: source syntax, metadata, config composition and architecture.')
