#!/usr/bin/env python3
"""
GNN4siRNA Evaluation Interface

Predict siRNA binding efficacy against the default EGFP target mRNA.

Can be used as a CLI tool or imported as a Python module:

    # CLI
    python evaluate.py --siRNA AUGGUGAGCAAGGGCGAGG

    # Module
    from evaluate import evaluate
    result = evaluate("AUGGUGAGCAAGGGCGAGG")

Requires:
    - A trained model (run `pixi run train` first)
    - Preprocessed training data (dataset_2)
"""

import argparse

from predict import predict

EGFP_MRNA = (
    "ATGGTGAGCAAGGGCGAGGAGCTGTTCACCGGGGTGGTGCCCATCCTGGTCGAGCTGGACGGCGACGTAA"
    "ACGGCCACAAGTTCAGCGTGTCCGGCGAGGGCGAGGGCGATGCCACCTACGGCAAGCTGACCCTGAAGTT"
    "CATCTGCACCACCGGCAAGCTGCCCGTGCCCTGGCCCACCCTCGTGACCACCCTGACCTACGGCGTGCAG"
    "TGCTTCAGCCGCTACCCCGACCACATGAAGCAGCACGACTTCTTCAAGTCCGCCATGCCCGAAGGCTACG"
    "TCCAGGAGCGCACCATCTTCTTCAAGGACGACGGCAACTACAAGACCCGCGCCGAGGTGAAGTTCGAGGG"
    "CGACACCCTGGTGAACCGCATCGAGCTGAAGGGCATCGACTTCAAGGAGGACGGCAACATCCTGGGGCAC"
    "AAGCTGGAGTACAACTACAACAGCCACAACGTCTATATCATGGCCGACAAGCAGAAGAACGGCATCAAGG"
    "TGAACTTCAAGATCCGCCACAACATCGAGGACGGCAGCGTGCAGCTCGCCGACCACTACCAGCAGAACAC"
    "CCCCATCGGCGACGGCCCCGTGCTGCTGCCCGACAACCACTACCTGAGCACCCAGTCCGCCCTGAGCAAA"
    "GACCCCAACGAGAAGCGCGATCACATGGTCCTGCTGGAGTTCGTGACCGCCGCCGGGATCACTCTCGGCA"
    "TGGACGAGCTGTACAAGTAA"
)


def evaluate(sirna_seq, use_rnaup=True, verbose=False):
    """Predict binding efficacy for an siRNA sequence against EGFP mRNA.

    Args:
        sirna_seq: siRNA nucleotide sequence (DNA or RNA, >=19 nt)
        use_rnaup: Whether to attempt RNAup folding computation
        verbose: Print progress messages

    Returns:
        float: Predicted efficacy value
    """
    return predict(
        sirna_seq=sirna_seq,
        mrna_seq=EGFP_MRNA,
        use_rnaup=use_rnaup,
        verbose=verbose,
    )


def main():
    parser = argparse.ArgumentParser(
        description="GNN4siRNA evaluation – predict siRNA efficacy against EGFP"
    )
    parser.add_argument("--siRNA", required=True, help="siRNA sequence")
    parser.add_argument("--quiet", action="store_true", help="JSON output only")
    parser.add_argument("--no-rnaup", action="store_true",
                        help="Skip RNAup computation")
    args = parser.parse_args()

    val = evaluate(
        args.siRNA,
        use_rnaup=not args.no_rnaup,
        verbose=not args.quiet,
    )

    if args.quiet:
        import json
        print(json.dumps({"siRNA": args.siRNA, "predicted_efficacy": round(val, 6)}))
    else:
        print(f"Predicted efficacy: {val:.6f}")


if __name__ == "__main__":
    main()
