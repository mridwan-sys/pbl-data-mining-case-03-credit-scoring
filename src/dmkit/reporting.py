"""Membuat tabel hasil yang siap ditempel ke artikel."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def summarize(results: pd.DataFrame, metrics=None, by: str = "model") -> pd.DataFrame:
    """Rata-rata plus simpangan baku setiap metrik per model."""
    skip = {"model", "seed", "fold"}
    metrics = list(metrics) if metrics else [c for c in results.columns if c not in skip]
    agg = results.groupby(by)[metrics].agg(["mean", "std"])
    out = pd.DataFrame(index=agg.index)
    for metric in metrics:
        mean = agg[(metric, "mean")]
        std = agg[(metric, "std")].fillna(0.0)
        out[metric] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(mean, std)]
    return out.reset_index()


def to_markdown(df: pd.DataFrame, path: str | Path | None = None, caption: str = "") -> str:
    """Tabel markdown; bila `path` diisi, sekalian disimpan."""
    lines = []
    if caption:
        lines.append(f"**{caption}**\n")
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    lines += [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    text = "\n".join(lines)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text + "\n", encoding="utf-8")
    return text


def save_results(results: pd.DataFrame, outdir: str | Path, name: str = "hasil") -> dict:
    """Simpan hasil mentah dan ringkasannya sekaligus."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    raw_path = outdir / f"{name}_mentah.csv"
    results.to_csv(raw_path, index=False)
    summary = summarize(results)
    summary.to_csv(outdir / f"{name}_ringkasan.csv", index=False)
    md = to_markdown(summary, outdir / f"{name}_tabel.md", caption=f"Hasil: {name}")
    return {"mentah": str(raw_path), "ringkasan": summary, "markdown": md}
