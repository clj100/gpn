import argparse
import os
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from gpn.data import Tokenizer, GenomeMSA
from gpn.msa.logits import MLMforLogitsModel


def _to_device(x: Optional[torch.Tensor], device: torch.device) -> Optional[torch.Tensor]:
    if x is None:
        return None
    return x.to(device, non_blocking=True)


def compute_acgt_logits(
    genome_msa: GenomeMSA,
    model_path: str,
    chrom: str,
    pos_list_1based: np.ndarray,
    window_size: int = 512,
    batch_size: int = 64,
    use_aux_features: bool = True,
    device_str: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute average (fwd+rev) A/C/G/T logits at each position.

    Returns
    - logits: float32 array of shape (N, 4) for A,C,G,T
    - obs_idx: int array of shape (N,), observed base index in {0..3} or -1 if non-ACGT
    """
    device = torch.device(
        device_str
        if device_str is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = MLMforLogitsModel(model_path).to(device)
    model.eval()

    tok = Tokenizer()
    mask_id = tok.mask_token_id()
    nuc_id_start = tok.nucleotide_token_id_start()
    nuc_id_end = tok.nucleotide_token_id_end()  # exclusive

    pf = window_size // 2
    pr = pf - 1 if window_size % 2 == 0 else pf

    all_logits: List[np.ndarray] = []
    all_obs_idx: List[np.ndarray] = []

    chroms_batch = None  # reuse when possible

    for i in tqdm(range(0, len(pos_list_1based), batch_size), desc="Scanning"):
        batch_pos1 = pos_list_1based[i : i + batch_size]
        n = len(batch_pos1)
        pos0 = batch_pos1 - 1
        start = pos0 - window_size // 2
        end = pos0 + window_size // 2

        if chroms_batch is None or len(chroms_batch) != n:
            chroms_batch = [str(chrom)] * n

        # Fetch MSA windows (tokenized): shape (n, W, species)
        msa_fwd, msa_rev = genome_msa.get_msa_batch_fwd_rev(
            chroms_batch, start, end, tokenize=True
        )

        # Observed base at the center (target species is column 0)
        ref_ids = msa_fwd[:, pf, 0]
        obs_idx = ref_ids.astype(np.int64) - nuc_id_start
        obs_idx[(obs_idx < 0) | (obs_idx >= (nuc_id_end - nuc_id_start))] = -1
        obs_idx = obs_idx.astype(np.int64)

        input_ids_fwd = msa_fwd[:, :, 0].copy().astype(np.int64)
        input_ids_rev = msa_rev[:, :, 0].copy().astype(np.int64)
        aux_fwd = msa_fwd[:, :, 1:].copy() if use_aux_features else None
        aux_rev = msa_rev[:, :, 1:].copy() if use_aux_features else None

        input_ids_fwd[:, pf] = mask_id
        input_ids_rev[:, pr] = mask_id

        # Torch tensors
        input_ids_fwd_t = _to_device(
            torch.from_numpy(input_ids_fwd), device
        )  # (n, W)
        input_ids_rev_t = _to_device(torch.from_numpy(input_ids_rev), device)
        pos_fwd_t = _to_device(torch.full((n,), pf, dtype=torch.long), device)
        pos_rev_t = _to_device(torch.full((n,), pr, dtype=torch.long), device)
        aux_fwd_t = (
            _to_device(torch.from_numpy(aux_fwd.astype(np.int64)), device)
            if aux_fwd is not None
            else None
        )
        aux_rev_t = (
            _to_device(torch.from_numpy(aux_rev.astype(np.int64)), device)
            if aux_rev is not None
            else None
        )

        with torch.no_grad():
            logits = model(
                input_ids_fwd=input_ids_fwd_t,
                aux_features_fwd=aux_fwd_t,
                pos_fwd=pos_fwd_t,
                input_ids_rev=input_ids_rev_t,
                aux_features_rev=aux_rev_t,
                pos_rev=pos_rev_t,
            )
            logits = logits.detach().cpu().numpy().astype(np.float32)  # (n,4)

        all_logits.append(logits)
        all_obs_idx.append(obs_idx)

    logits = np.vstack(all_logits)
    obs_idx = np.concatenate(all_obs_idx)
    return logits, obs_idx


def logits_to_logprob(logits: np.ndarray) -> np.ndarray:
    # stable log softmax
    m = logits.max(axis=1, keepdims=True)
    x = logits - m
    logsumexp = m + np.log(np.exp(x).sum(axis=1, keepdims=True))
    return logits - logsumexp


def compute_conservation_like_score(logits: np.ndarray, obs_idx: np.ndarray) -> np.ndarray:
    """Return per-base score: higher is more conserved/predictable.

    Defined as negative NLL of the observed base: score = log p(x_true).
    Non-ACGT positions (obs_idx=-1) become NaN.
    """
    logp = logits_to_logprob(logits)
    scores = np.full((len(obs_idx),), np.nan, dtype=np.float32)
    valid = obs_idx >= 0
    scores[valid] = logp[np.arange(len(obs_idx))[valid], obs_idx[valid]]
    return scores


def smooth_signal(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x.copy()
    # Fill NaNs by linear interpolation for smoothing, then restore NaNs
    s = pd.Series(x)
    interp = s.interpolate(limit_direction="both")
    sm = interp.rolling(window, center=True, min_periods=1).mean().to_numpy()
    sm[np.isnan(s)] = np.nan
    return sm


def mask_three_nt_periodicity(scores: np.ndarray, min_len: int, thresh: float = 0.15) -> np.ndarray:
    """Heuristically mask coding-like regions by 3-nt periodicity.

    Returns a boolean mask of positions to keep (True = non-coding-like).
    """
    keep = np.ones_like(scores, dtype=bool)
    valid = ~np.isnan(scores)
    idx = np.where(valid)[0]
    if len(idx) < min_len:
        return keep
    # Compute local frame means over a sliding chunk to estimate periodicity
    chunk = max(min_len, 150)
    for start in range(idx[0], idx[-1] + 1, chunk):
        end = min(start + chunk, len(scores))
        seg = scores[start:end]
        seg_valid = ~np.isnan(seg)
        if seg_valid.sum() < min_len // 2:
            continue
        frame_means = []
        for f in range(3):
            frame_vals = seg[f::3]
            frame_vals = frame_vals[~np.isnan(frame_vals)]
            if len(frame_vals) == 0:
                frame_means.append(np.nan)
            else:
                frame_means.append(np.mean(frame_vals))
        frame_means = np.array(frame_means)
        if np.isnan(frame_means).any():
            continue
        # Periodicity index: normalized spread across frames
        spread = frame_means.max() - frame_means.min()
        overall = np.nanmean(seg)
        denom = np.maximum(np.abs(overall), 1e-4)
        idx_periodic = spread / denom
        if idx_periodic > thresh:
            keep[start:end] = False
    return keep


def intervals_from_mask(pos1: np.ndarray, mask: np.ndarray) -> List[Tuple[int, int]]:
    """Given 1-based positions and a boolean mask over them, merge contiguous True spans.
    Returns list of (start0, end0) BED-style 0-based half-open intervals.
    """
    assert len(pos1) == len(mask)
    if len(pos1) == 0:
        return []
    spans = []
    in_span = False
    span_start = None
    for i in range(len(pos1)):
        if mask[i] and not in_span:
            in_span = True
            span_start = pos1[i] - 1  # 0-based start
        elif not mask[i] and in_span:
            in_span = False
            spans.append((span_start, pos1[i - 1]))  # end is last covered pos (1-based)
    if in_span:
        spans.append((span_start, pos1[-1]))
    return spans


def call_candidate_ncrnas(
    chrom: str,
    pos1: np.ndarray,
    scores_smoothed: np.ndarray,
    min_len: int = 200,
    top_quantile: float = 0.995,
    filter_periodicity: bool = True,
) -> pd.DataFrame:
    # Threshold by top quantile on valid positions
    valid = ~np.isnan(scores_smoothed)
    if valid.sum() == 0:
        return pd.DataFrame(columns=["chrom", "start", "end", "score_mean", "score_median", "length"])  # empty
    th = np.nanquantile(scores_smoothed[valid], top_quantile)
    above = valid & (scores_smoothed >= th)

    if filter_periodicity:
        noncoding_like = mask_three_nt_periodicity(scores_smoothed, min_len=min_len)
        above &= noncoding_like

    spans = intervals_from_mask(pos1, above)
    if not spans:
        return pd.DataFrame(columns=["chrom", "start", "end", "score_mean", "score_median", "length"])  # empty

    rows = []
    for s0, e0 in spans:
        length = e0 - s0
        if length < min_len:
            continue
        # indices in pos1 that fall in [s0, e0)
        idx = (pos1 - 1 >= s0) & (pos1 - 1 < e0)
        vals = scores_smoothed[idx]
        rows.append(
            dict(
                chrom=str(chrom),
                start=int(s0),
                end=int(e0),
                score_mean=float(np.nanmean(vals)),
                score_median=float(np.nanmedian(vals)),
                length=int(length),
            )
        )
    return pd.DataFrame(rows).sort_values(["score_mean", "length"], ascending=[False, False])


def maybe_filter_protein_coding_exons(calls: pd.DataFrame, gtf_path: Optional[str]) -> pd.DataFrame:
    """Optionally remove intervals overlapping protein-coding exons (best-effort parse)."""
    if gtf_path is None or calls.empty:
        return calls
    try:
        gtf = pd.read_csv(
            gtf_path,
            sep="\t",
            header=None,
            comment="#",
            names=[
                "chrom",
                "source",
                "feature",
                "start",
                "end",
                "score",
                "strand",
                "frame",
                "attribute",
            ],
        )
        gtf["chrom"] = gtf["chrom"].astype(str)
        exons = gtf[gtf["feature"] == "exon"].copy()
        # crude protein_coding filter
        exons = exons[exons["attribute"].str.contains("protein_coding", na=False)]
        # to BED0
        exons["start0"] = exons["start"].astype(int) - 1
        exons["end0"] = exons["end"].astype(int)
        # naive overlap check
        def has_overlap(row):
            chrom = row["chrom"]
            s0, e0 = row["start"], row["end"]
            hits = exons[(exons["chrom"] == chrom) & (exons["start0"] < e0) & (exons["end0"] > s0)]
            return len(hits) > 0

        calls = calls[~calls.apply(has_overlap, axis=1)].reset_index(drop=True)
        return calls
    except Exception:
        # If anything goes wrong, return unfiltered
        return calls


def main():
    p = argparse.ArgumentParser(description="Predict candidate ncRNAs using GPN-MSA masked LM")
    p.add_argument("--msa-path", required=True, help="Path to Multiz100way (zarr) for GenomeMSA")
    p.add_argument("--model", default="songlab/gpn-msa-sapiens", help="Hugging Face model path")
    p.add_argument("--chrom", required=True, help="Chromosome name, e.g., '1'")
    p.add_argument("--start", type=int, required=True, help="1-based inclusive start position")
    p.add_argument("--end", type=int, required=True, help="1-based inclusive end position")
    p.add_argument("--window-size", type=int, default=512, help="Model context window size")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out-dir", default="results", help="Output directory")
    p.add_argument("--gtf", default=None, help="Optional GTF to filter coding exons")
    p.add_argument("--min-len", type=int, default=200, help="Minimum interval length (bp)")
    p.add_argument("--quantile", type=float, default=0.995, help="Top quantile threshold for scores")
    p.add_argument("--smooth", type=int, default=51, help="Smoothing window (bp)")
    p.add_argument("--no-aux", action="store_true", help="Disable aux MSA features")
    p.add_argument("--device", default=None, help="Force device, e.g., 'cuda' or 'cpu'")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Build position list (1-based)
    pos1 = np.arange(args.start, args.end + 1, dtype=np.int64)

    # Load MSA
    genome_msa = GenomeMSA(args.msa_path, subset_chroms=[str(args.chrom)], in_memory=False)

    # Compute logits and observed base indices
    logits, obs_idx = compute_acgt_logits(
        genome_msa,
        args.model,
        chrom=str(args.chrom),
        pos_list_1based=pos1,
        window_size=args.window_size,
        batch_size=args.batch_size,
        use_aux_features=not args.no_aux,
        device_str=args.device,
    )

    # Convert to conservation-like score (log p(true_base)) and smooth
    scores = compute_conservation_like_score(logits, obs_idx)
    scores_smoothed = smooth_signal(scores, window=args.smooth)

    # Call candidate intervals
    calls = call_candidate_ncrnas(
        chrom=str(args.chrom),
        pos1=pos1,
        scores_smoothed=scores_smoothed,
        min_len=args.min_len,
        top_quantile=args.quantile,
        filter_periodicity=True,
    )

    # Optional: filter out protein-coding exons
    calls = maybe_filter_protein_coding_exons(calls, args.gtf)

    # Save outputs
    bed_path = os.path.join(args.out_dir, f"ncrna_candidates_chr{args.chrom}_{args.start}_{args.end}.bed")
    csv_path = os.path.join(args.out_dir, f"ncrna_candidates_chr{args.chrom}_{args.start}_{args.end}.csv")
    track_path = os.path.join(args.out_dir, f"conservation_like_chr{args.chrom}_{args.start}_{args.end}.tsv")

    if not calls.empty:
        calls[["chrom", "start", "end", "score_mean", "length"]].to_csv(
            bed_path, sep="\t", header=False, index=False
        )
        calls.to_csv(csv_path, index=False)
    else:
        # create empty files for consistency
        open(bed_path, "w").close()
        pd.DataFrame(columns=["chrom", "start", "end", "score_mean", "score_median", "length"]).to_csv(
            csv_path, index=False
        )

    # Per-base track for visualization
    track_df = pd.DataFrame(
        {
            "chrom": str(args.chrom),
            "pos1": pos1,
            "score": scores,
            "score_smoothed": scores_smoothed,
            "obs_idx": obs_idx,
        }
    )
    track_df.to_csv(track_path, sep="\t", index=False)

    print(f"Saved BED: {bed_path}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved per-base track: {track_path}")


if __name__ == "__main__":
    main()
