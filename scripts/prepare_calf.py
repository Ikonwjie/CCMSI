import argparse
from pathlib import Path


def project_embeddings(embeddings, components=500, seed=42):
    from sklearn.decomposition import PCA

    return PCA(n_components=components, svd_solver="randomized", random_state=seed).fit_transform(embeddings.T)


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--gpt2-path", type=Path, default=root / "weights/gpt2")
    parser.add_argument("--output", type=Path, default=root / "weights/calf/wte_pca_500.pt")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    import torch
    from transformers import GPT2Model

    model = GPT2Model.from_pretrained(args.gpt2_path, local_files_only=True)
    embeddings = model.wte.weight.detach().cpu().numpy()
    projected = project_embeddings(embeddings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(projected, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
