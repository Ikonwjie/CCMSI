import torch
from transformers import AutoModel


def covariance_matched_bank(embeddings, generator):
    source = embeddings.detach().cpu().double()
    count = source.shape[0]
    mean = source.mean(dim=0, keepdim=True)
    centered = source - mean
    covariance = centered.T @ centered / (count - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    covariance_root = eigenvectors * eigenvalues.clamp_min(0).sqrt().unsqueeze(0)
    random = torch.randn(source.shape, generator=generator, dtype=torch.float64)
    random -= random.mean(dim=0, keepdim=True)
    random_covariance = random.T @ random / (count - 1)
    random_values, random_vectors = torch.linalg.eigh(random_covariance)
    inverse_root = (random_vectors * random_values.clamp_min(1e-12).rsqrt().unsqueeze(0)) @ random_vectors.T
    matched = random @ inverse_root @ covariance_root.T + mean
    return matched.to(dtype=embeddings.dtype, device=embeddings.device)


def load_cross_vocabulary(path, hidden_size):
    model = AutoModel.from_pretrained(path, local_files_only=True)
    if model.config.model_type != "roberta":
        raise ValueError("GPT-CrossVocab requires a RoBERTa checkpoint")
    embeddings = model.get_input_embeddings().weight.detach().clone()
    if embeddings.shape != (50265, hidden_size) or hidden_size != 768:
        raise ValueError("GPT-CrossVocab requires RoBERTa-base: vocabulary=50265, width=768")
    return embeddings
