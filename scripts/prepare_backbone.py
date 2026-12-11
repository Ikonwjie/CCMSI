import argparse
import json
from pathlib import Path

MODELS = {
    "roberta": ("FacebookAI/roberta-base", "roberta-base", "roberta", 768),
    "gpt2": ("openai-community/gpt2", "gpt2", "gpt2", 768),
    "qwen2": ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", "qwen2", 896),
    "llama2": ("meta-llama/Llama-2-7b-hf", "Llama-2-7b-hf", "llama", 4096),
    "bert": ("google-bert/bert-base-uncased", "bert-base-uncased", "bert", 768),
}
ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="gpt2")
    parser.add_argument("--local-path", type=Path, help="Use an existing model directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--download", action="store_true", help="Explicitly allow downloading the selected model")
    args = parser.parse_args(argv)
    if args.local_path and args.download:
        parser.error("Choose --local-path or --download")
    repo, folder, model_type, width = MODELS[args.model]
    output = args.output or ROOT / "weights" / folder
    output = output.absolute()
    if args.local_path:
        source = args.local_path.expanduser().resolve(strict=True)
    elif output.is_dir():
        source = output.resolve()
    else:
        from huggingface_hub import snapshot_download
        try:
            source = Path(snapshot_download(
                repo, revision=args.revision, local_files_only=not args.download,
                allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json",
                                "pytorch_model*.bin", "pytorch_model*.bin.index.json",
                                "tokenizer*", "vocab.json", "merges.txt", "special_tokens_map.json"]))
        except OSError as exc:
            raise SystemExit(f"Local {repo} not found. Use --local-path, or explicitly --download. "
                             "LLaMA downloads require access to the model on Hugging Face.") from exc
    metadata = json.loads((source / "config.json").read_text())
    actual_width = metadata.get("hidden_size", metadata.get("n_embd"))
    if metadata.get("model_type") != model_type or actual_width != width:
        raise ValueError(f"Expected {repo}: model_type={model_type}, hidden_size={width}")
    if not (list(source.glob("*.safetensors")) or list(source.glob("pytorch_model*.bin"))):
        raise FileNotFoundError(f"No model weights in {source}")
    for filename in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = source / filename
        if index.is_file():
            for shard in set(json.loads(index.read_text())["weight_map"].values()):
                if not (source / shard).is_file():
                    raise FileNotFoundError(source / shard)
    if args.model == "gpt2":
        for filename in ("vocab.json", "merges.txt"):
            if not (source / filename).is_file():
                raise FileNotFoundError(f"GPT-2 baselines also need tokenizer file: {source / filename}")
    if output.exists() or output.is_symlink():
        if output.resolve() != source.resolve():
            raise FileExistsError(f"Output already points to another location: {output}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.symlink_to(source, target_is_directory=True)
    print(json.dumps({"model": repo, "path": str(output), "source": str(source),
                      "download_requested": args.download}, indent=2))


if __name__ == "__main__":
    main()
