"""
Milestone 2: Understand Late-Interaction (MaxSim) from scratch.

Standard RAG compresses an entire page into ONE vector (1 x D).
Visual RAG (ColPali / ColSmol) keeps ONE vector PER IMAGE PATCH (N_patches x D)
and ONE vector PER QUERY TOKEN (N_tokens x D), then scores them with MaxSim:

    MaxSim(Q, P) = sum_{i in Q} max_{j in P} (q_i . p_j)

This script demonstrates the exact math on toy tensors and checks edge cases.
"""

import torch
import torch.nn.functional as F


def maxsim_score(query_emb: torch.Tensor, doc_emb: torch.Tensor) -> torch.Tensor:
    """
    Compute late-interaction MaxSim score between one query and one document.

    Args:
        query_emb: Tensor of shape (num_query_tokens, dim)
        doc_emb:   Tensor of shape (num_doc_patches, dim)
    """
    q = F.normalize(query_emb, p=2, dim=-1)
    d = F.normalize(doc_emb, p=2, dim=-1)

    # Pairwise cosine similarity matrix: (num_query_tokens, num_doc_patches)
    sim_matrix = q @ d.T

    # For each query token, find the single best-matching document patch
    max_per_token, best_patch_idx = sim_matrix.max(dim=-1)

    # Sum the best matches across all query tokens
    return max_per_token.sum(), best_patch_idx


def single_vector_score(query_emb: torch.Tensor, doc_emb: torch.Tensor) -> torch.Tensor:
    """Standard dense retrieval: mean-pool tokens & patches into 1 vector each."""
    q_mean = F.normalize(query_emb.mean(dim=0, keepdim=True), p=2, dim=-1)
    d_mean = F.normalize(doc_emb.mean(dim=0, keepdim=True), p=2, dim=-1)
    return (q_mean @ d_mean.T).squeeze()


def main() -> None:
    torch.manual_seed(42)
    dim = 64

    # Suppose a document has 100 visual patches, and ONLY patch #37 contains a specific
    # table cell ("Q3 Revenue: $4.2M"), while the other 99 patches are unrelated noise.
    doc_patches = torch.randn(100, dim) * 0.2
    target_signal = F.normalize(torch.randn(dim), p=2, dim=0)
    doc_patches[37] = target_signal * 3.0  # Strong match in one patch

    # Query has 4 tokens; token #2 looks specifically for that table cell
    query_tokens = torch.randn(4, dim) * 0.2
    query_tokens[2] = target_signal * 3.0

    # Unrelated distractor document
    noise_doc = torch.randn(100, dim) * 0.2

    ms_match, best_idx = maxsim_score(query_tokens, doc_patches)
    ms_noise, _ = maxsim_score(query_tokens, noise_doc)

    sv_match = single_vector_score(query_tokens, doc_patches)
    sv_noise = single_vector_score(query_tokens, noise_doc)

    print("=== Late Interaction (MaxSim) vs Single-Vector Pooling ===")
    print(f"Single-Vector Cosine -> Target: {sv_match:.4f} | Noise: {sv_noise:.4f}")
    print(f"MaxSim Score         -> Target: {ms_match:.4f} | Noise: {ms_noise:.4f}")
    print(f"Query token #2 matched patch index: {best_idx[2].item()} (expected 37)")


if __name__ == "__main__":
    main()
