import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pretrained_hashes(case):
    if case['model'] not in {'calf', 'timellm', 'gpt4ts'}:
        return {}
    root = Path(case['backbone_path'])
    weights = sorted(root.glob('*.safetensors')) + sorted(root.glob('pytorch_model*.bin'))
    if not weights:
        raise FileNotFoundError(f'Missing pretrained weights: {root}')
    files = {'backbone/' + path.name: path for path in [root / 'config.json', *weights]}
    if case['model'] == 'calf':
        files['calf/wte_pca_500.pt'] = ROOT.parent / 'weights/calf/wte_pca_500.pt'
    hashes = {}
    for name, path in files.items():
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        hashes[name] = digest.hexdigest()
    return hashes


def implementation_sha256():
    files = [ROOT / "run.py"]
    for folder in ("suite", "baselines", "additional", "data_provider", "utils"):
        files.extend((ROOT / folder).rglob("*.py"))

    files.extend(ROOT.parent / name for name in ("run_experiment.py", "data_provider/reproduction_csv.py",
                                                "utils/reproduction.py", "utils/linux_runtime.py"))
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(ROOT.parent)).encode())
        digest.update(path.read_bytes())
    pca = ROOT.parent / "weights/calf/wte_pca_500.pt"
    if pca.is_file():
        digest.update(b"weights/calf/wte_pca_500.pt")
        digest.update(pca.read_bytes())
    return digest.hexdigest()
