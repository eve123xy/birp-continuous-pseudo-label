"""Same-prior, all-pixel control for the fixed external cohorts."""
import hashlib
import json
import sys
from pathlib import Path

target, seed = sys.argv[1], int(sys.argv[2])
assert target in ('breast', 'oasbud') and seed in (1337, 2027, 2028)
root = Path('./runs/birp_external_control_20261106') / target
experiment = Path('./runs/birp_external_hard_prior_20261109')
sys.path.insert(0, str(root / 'src'))
import run_control

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest = {'runner.py': sha(experiment / 'runner.py')}
manifest.update({f'{name}_provenance': sha(root.parent / name / 'provenance.json') for name in ('breast', 'oasbud')})
if manifest != json.loads((experiment / 'manifest.json').read_text()):
    raise ValueError('Experiment code or data provenance changed')
run_control.verify_inputs(root)
passed = json.loads((root / 'preflight/passed.json').read_text())
if not passed['passed'] or passed['provenance_sha256'] != sha(root / 'provenance.json'):
    raise ValueError('Preflight failed or provenance changed')
cfg = json.loads((root / 'training_template.json').read_text())
cfg.update(seed=seed, pseudo_mode='hard_prior', agree_power=1.5)
warmup = root / 'runs' / f'seed{seed}' / 'warmup/last.pt'
if not warmup.is_file():
    raise FileNotFoundError(warmup)
run_control.train(root, cfg, experiment / target / f'seed{seed}', start=str(warmup))
