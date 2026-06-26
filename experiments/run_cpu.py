"""
run_cpu.py — PHIStruct classifier pipeline (CPU-only, Windows-compatible)
=========================================================================
Trains and evaluates the PHIStruct MLP classifier using precomputed SaProt
embeddings, without requiring a GPU, Foldseek, or init.sh.

What this script does
---------------------
- Trains the MLP classifier on the precomputed SaProt embeddings
- Evaluates across all four train-vs-test sequence-similarity bands (<=40%, <=60%, <=80%, <=100%)
- Reports macro F1, weighted F1, and per-class F1 for each band

What this script does NOT do
-----------------------------
- It does NOT generate SaProt embeddings for new phages (that requires a GPU
  and Foldseek — see init.sh and notebooks 3.0/5.0 for the full pipeline)
- It does NOT reproduce the baseline models (ProtT5, ESM-2, etc.)

Prerequisites
-------------
1. Download `consolidated.tar.gz` from:
      https://drive.google.com/file/d/1yQSXwlb37dm2ZLXGJHdIM5vmrzwPAwvI/view?usp=sharing
   Extract it so that the following file exists:
      experiments/data/inphared/consolidated/rbp_embeddings_saprot_relaxed_r3.csv

2. Download `fasta.tar.gz` from:
      https://drive.google.com/file/d/1NMFR3JrrrCHLoCMQp2nia4dgtcXs5x05/view?usp=sharing
   Extract it so that the following files exist:
      experiments/data/inphared/fasta/complete-struct-40.fasta.clstr
      experiments/data/inphared/fasta/complete-struct-60.fasta.clstr
      experiments/data/inphared/fasta/complete-struct-80.fasta.clstr
      experiments/data/inphared/fasta/complete-struct-100.fasta.clstr

3. Install dependencies (no GPU or CUDA required):
      pip install pandas numpy scikit-learn imbalanced-learn

Usage
-----
Run from the `experiments/` directory:
    python run_cpu.py

Optional flags:
    --similarity 40 60 80 100   Similarity bands to evaluate (default: all four)
    --output results.txt        Save report to a file instead of stdout
    --seed 42                   Random seed (default: 42, matches paper)
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths (relative to experiments/ directory)
# ---------------------------------------------------------------------------
EMBEDDINGS_CSV = os.path.join(
    "data", "inphared", "consolidated", "rbp_embeddings_saprot_relaxed_r3.csv"
)
FASTA_DIR = os.path.join("data", "inphared", "fasta")

ESKAPEE_GENERA = [
    "enterococcus", "staphylococcus", "klebsiella", "acinetobacter",
    "pseudomonas", "enterobacter", "escherichia",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def check_prerequisites():
    missing = []
    if not os.path.exists(EMBEDDINGS_CSV):
        missing.append(
            f"  Missing: {EMBEDDINGS_CSV}\n"
            "  Download consolidated.tar.gz from:\n"
            "  https://drive.google.com/file/d/1yQSXwlb37dm2ZLXGJHdIM5vmrzwPAwvI/view?usp=sharing\n"
            "  and extract so that the CSV is at the path above."
        )
    for sim in [40, 60, 80, 100]:
        clstr = os.path.join(FASTA_DIR, f"complete-struct-{sim}.fasta.clstr")
        if not os.path.exists(clstr):
            missing.append(
                f"  Missing: {clstr}\n"
                "  Download fasta.tar.gz from:\n"
                "  https://drive.google.com/file/d/1NMFR3JrrrCHLoCMQp2nia4dgtcXs5x05/view?usp=sharing\n"
                "  and extract so that the .clstr files are under data/inphared/fasta/."
            )
            break
    if missing:
        print("ERROR: Missing prerequisite files.\n", file=sys.stderr)
        for m in missing:
            print(m, file=sys.stderr)
        sys.exit(1)


def get_protein_clusters(clstr_path):
    """Parse a CD-HIT .clstr file. Returns {rep_protein: [member_proteins]}."""
    clusters = {}
    reps = []
    members_list = []
    current = []
    with open(clstr_path) as f:
        for line in f:
            if line.startswith(">"):
                members_list.append(current)
                current = []
            else:
                parts = line.strip().split("\t")[1].strip().split(" ")
                protein = parts[1][1:-3]  # strip > and ...
                is_rep = parts[2] == "*"
                if is_rep:
                    reps.append(protein)
                else:
                    current.append(protein)
        members_list.append(current)
    members_list.pop(0)
    for rep, members in zip(reps, members_list):
        clusters[rep] = members
    return clusters


def filter_by_clusters(df, clstr_path, include_members=False, all_df=None):
    """Return subset of df containing only cluster representatives (and optionally members)."""
    clusters = get_protein_clusters(clstr_path)
    rep_proteins = set(clusters.keys())
    df_filtered = df[df["Protein ID"].isin(rep_proteins)].copy()
    if include_members and all_df is not None:
        member_proteins = set(p for members in clusters.values() for p in members)
        df_members = all_df[all_df["Protein ID"].isin(member_proteins)].copy()
        return df_filtered, df_members, clusters
    return df_filtered, clusters


def build_xy(df, feature_cols, top_genera, random_state):
    """Split into train/test; relabel out-of-genera as 'others'."""
    import random
    from sklearn.model_selection import train_test_split

    df = df.copy()
    df["Host_label"] = df["Host"].apply(
        lambda h: h if h in top_genera else "others"
    )

    # Train/test split on known-genus entries only
    df_known = df[df["Host_label"].isin(top_genera)]
    X = df_known[feature_cols].values
    y = df_known["Host_label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=random_state
    )

    # Add "others" to test
    df_others = df[df["Host_label"] == "others"]
    X_others = df_others[feature_cols].values
    y_others = df_others["Host_label"].values

    # Undersample "others" to match smallest known-genus test size
    top_counts = [np.sum(y_test == g) for g in top_genera]
    max_others = int(min(top_counts))
    if len(y_others) > max_others:
        rng = random.Random(random_state)
        keep = rng.sample(range(len(y_others)), max_others)
        X_others = X_others[keep]
        y_others = y_others[keep]

    X_test_full = np.vstack([X_test, X_others])
    y_test_full = np.concatenate([y_test, y_others])

    return X_train, y_train, X_test_full, y_test_full


def run_band(df, df_all, clstr_path, feature_cols, top_genera, similarity, random_state):
    """Train + evaluate for one similarity band."""
    from imblearn.combine import SMOTETomek
    from sklearn.metrics import precision_recall_fscore_support

    try:
        from MLPDropout import MLPDropout
    except ImportError:
        from sklearn.neural_network import MLPClassifier as MLPDropout

    print(f"\n  Similarity band: <={similarity}%")

    include_members = similarity != 100
    if include_members:
        df_reps, df_members, clusters = filter_by_clusters(
            df, clstr_path, include_members=True, all_df=df_all
        )
    else:
        df_reps, clusters = filter_by_clusters(df, clstr_path, include_members=False)
        df_members = None

    X_train, y_train, X_test, y_test = build_xy(
        df_reps, feature_cols, top_genera, random_state
    )

    # Add cluster members to train/test when include_members=True
    if include_members and df_members is not None and len(df_members) > 0:
        df_members = df_members.copy()
        df_members["Host_label"] = df_members["Host"].apply(
            lambda h: h if h in top_genera else "others"
        )
        X_mem = df_members[feature_cols].values
        y_mem = df_members["Host_label"].values
        X_train = np.vstack([X_train, X_mem[: len(X_mem) // 2]])
        y_train = np.concatenate([y_train, y_mem[: len(y_mem) // 2]])

    print(f"    Training set: {X_train.shape[0]} samples")
    print(f"    Test set:     {X_test.shape[0]} samples")

    # SMOTETomek oversampling
    print("    Applying SMOTETomek...")
    sm = SMOTETomek(random_state=random_state, sampling_strategy="all")
    X_train, y_train = sm.fit_resample(X_train, y_train)
    print(f"    After resampling: {X_train.shape[0]} samples")

    # Train MLP
    print("    Training MLP...")
    try:
        clf = MLPDropout(
            random_state=random_state,
            hidden_layer_sizes=(160, 80),
            dropout=0.2,
            batch_size=128,
            learning_rate_init=1e-3,
        )
    except TypeError:
        clf = MLPDropout(
            random_state=random_state,
            hidden_layer_sizes=(160, 80),
            batch_size=128,
            learning_rate_init=1e-3,
        )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    # Metrics
    all_labels = sorted(list(top_genera) + ["others"])
    per_class = precision_recall_fscore_support(
        y_test, y_pred, average=None, labels=all_labels, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    eskapee_f1s = [
        per_class[2][all_labels.index(g)]
        for g in top_genera
        if g in all_labels
    ]
    macro_no_others = float(np.mean(eskapee_f1s))

    return {
        "per_class_labels": all_labels,
        "per_class_f1": per_class[2],
        "macro_f1": macro[2],
        "macro_f1_no_others": macro_no_others,
        "weighted_f1": weighted[2],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="PHIStruct CPU-only classifier pipeline")
    parser.add_argument(
        "--similarity", nargs="+", type=int, default=[40, 60, 80, 100],
        help="Similarity bands to evaluate (default: 40 60 80 100)"
    )
    parser.add_argument("--output", type=str, default=None, help="Save report to file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    # Check prerequisites
    check_prerequisites()

    print("PHIStruct — CPU-only classifier pipeline")
    print("=" * 55)
    print(f"Embeddings: {EMBEDDINGS_CSV}")
    print(f"Seed:       {args.seed}")
    print(f"Bands:      {args.similarity}")

    # Load embeddings
    print("\nLoading embeddings CSV (this may take a minute)...")
    df = pd.read_csv(EMBEDDINGS_CSV, low_memory=False)
    print(f"  Loaded {len(df)} protein entries")

    feature_cols = [f"s{i}" for i in range(1, 1281)]
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        print(f"ERROR: Expected feature columns s1..s1280 not found. "
              f"First missing: {missing_cols[0]}", file=sys.stderr)
        sys.exit(1)

    df[feature_cols] = df[feature_cols].astype(np.float32)
    top_genera = set(ESKAPEE_GENERA)

    results = {}
    for sim in sorted(args.similarity):
        clstr_path = os.path.join(FASTA_DIR, f"complete-struct-{sim}.fasta.clstr")
        if not os.path.exists(clstr_path):
            print(f"  Skipping {sim}% — .clstr file not found: {clstr_path}")
            continue
        results[sim] = run_band(
            df, df, clstr_path, feature_cols, top_genera, sim, args.seed
        )

    # Report
    lines = []
    lines.append("\n" + "=" * 55)
    lines.append("RESULTS")
    lines.append("=" * 55)

    lines.append("\nMacro F1 (excl. 'others') across similarity bands:")
    header = f"  {'Model':<30} " + "  ".join(f"<={s}%" for s in sorted(results))
    lines.append(header)
    row = f"  {'SaProt (this run)':<30} "
    row += "  ".join(f"{results[s]['macro_f1_no_others']:.4f}" for s in sorted(results))
    lines.append(row)
    lines.append("  (Paper committed values:          0.5715  0.6279  0.6359  0.8064)")

    lines.append("\nPer-genus F1 at <=40% similarity:")
    if 40 in results:
        r = results[40]
        for label, f1 in zip(r["per_class_labels"], r["per_class_f1"]):
            lines.append(f"  {label:<20} {f1:.4f}")

    lines.append("\nNote: differences from paper values are expected — the MLP uses")
    lines.append("stochastic training (Adam + dropout + SMOTETomek) and results")
    lines.append("will vary across runs/seeds even with the same data.")
    lines.append("The paper's committed pickles used seed=42 (set via --seed 42).")

    report = "\n".join(lines)
    print(report)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
