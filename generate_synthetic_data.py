#!/usr/bin/env python3
"""
generate_synthetic_data.py — Generate an RS-based synthetic dataset for Group A
===============================================================================

This script generates synthetic training data using the Group A Response
Surface (RS) model published in Table 2 of the paper:

    "Predicting process and regeneration air conditions in LT3 molecular
     sieve desiccant wheels using machine learning and regression methods"

Model structure (paper Eq. (3)):

    y = c0 + sum(ci * xi) + sum(cii * xi^2) + sum(cij * xi * xj)

The two outputs are the process-air outlet temperature (Tpo) and outlet
humidity ratio (omega_po). The seven inputs are:

    Tpi, omega_pi, Tri, omega_ri, NDW, vpi, vri

with ranges taken from paper Table 1. The 36 RS coefficients (c0 ~ c35) are
copied verbatim from paper Table 2 and applied directly to the raw (uncoded)
input variables. Entries marked "—" in Table 2 are treated as 0.0.

IMPORTANT DISTINCTION — this dataset is NOT the paper's original data:

    Original paper:
        Novelaire -> 32,975 data -> RS/MLP/SVM/DT

    Current synthetic workflow:
        Sampled inputs -> published RS model -> synthetic dataset

In other words, this script does NOT reproduce the original 32,975 Novelaire
data points. It re-generates NEW data by (1) uniformly sampling inputs inside
the Table 1 ranges and (2) pushing them through the published RS approximation.
The resulting data is therefore an "RS-based synthetic dataset", not the paper's
original dataset. It should never be described as a reproduction of the paper's
original measurements.

Usage:
    python generate_synthetic_data.py --n-samples 32975 --output data/synthetic_group_a.csv --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

# ============================================================
# Variable ranges (paper Table 1)
# ============================================================
INPUT_RANGES: dict[str, tuple[float, float]] = {
    "Tpi": (24.0, 40.0),
    "omega_pi": (6.0, 18.0),
    "Tri": (66.0, 90.0),
    "omega_ri": (6.0, 18.0),
    "NDW": (6.0, 42.0),
    "vpi": (1.57, 3.88),
    "vri": (0.39, 5.88),
}

INPUT_COLS: list[str] = [
    "Tpi", "omega_pi", "Tri", "omega_ri", "NDW", "vpi", "vri"
]
OUTPUT_COLS: list[str] = ["Tpo", "omega_po"]

# ============================================================
# Group A Response Surface coefficients (paper Table 2)
# ============================================================
# The coefficients are ordered c0 ~ c35 and map to the 36 RS model terms as
# defined in build_rs_terms(). Entries marked "—" in Table 2 are 0.0.
#
# c0    = 1
# c1    = Tpi          c2   = omega_pi     c3   = Tri
# c4    = omega_ri     c5   = NDW          c6   = vpi
# c7    = vri
# c8    = Tpi*Tpi      c9   = Tpi*omega_pi c10  = omega_pi*omega_pi
# c11   = Tpi*Tri      c12  = omega_pi*Tri c13  = Tri*Tri
# c14   = Tpi*omega_ri c15  = omega_pi*omega_ri
# c16   = Tri*omega_ri c17  = omega_ri*omega_ri
# c18   = Tpi*NDW      c19  = omega_pi*NDW c20  = Tri*NDW
# c21   = omega_ri*NDW c22  = NDW*NDW
# c23   = Tpi*vpi      c24  = omega_pi*vpi c25  = Tri*vpi
# c26   = omega_ri*vpi c27  = NDW*vpi      c28  = vpi*vpi
# c29   = Tpi*vri      c30  = omega_pi*vri c31  = Tri*vri
# c32   = omega_ri*vri c33  = NDW*vri      c34  = vpi*vri
# c35   = vri*vri

RS_COEFF_TPO: np.ndarray = np.array(
    [
        -1.324345,   # c0  = 1
        0.582408,    # c1  = Tpi
        1.066389,    # c2  = omega_pi
        0.467960,    # c3  = Tri
        -0.853564,   # c4  = omega_ri
        0.498737,    # c5  = NDW
        -6.459390,   # c6  = vpi
        2.688596,    # c7  = vri
        -0.000880,   # c8  = Tpi*Tpi
        0.0,         # c9  = Tpi*omega_pi      ("—" in Table 2)
        -0.037339,   # c10 = omega_pi*omega_pi
        0.000366,    # c11 = Tpi*Tri
        0.010541,    # c12 = omega_pi*Tri
        -0.000319,   # c13 = Tri*Tri
        -0.004396,   # c14 = Tpi*omega_ri
        -0.002184,   # c15 = omega_pi*omega_ri
        0.000718,    # c16 = Tri*omega_ri
        0.011304,    # c17 = omega_ri*omega_ri
        -0.007978,   # c18 = Tpi*NDW
        0.012990,    # c19 = omega_pi*NDW
        0.001170,    # c20 = Tri*NDW
        0.001489,    # c21 = omega_ri*NDW
        -0.008805,   # c22 = NDW*NDW
        0.116457,    # c23 = Tpi*vpi
        0.0,         # c24 = omega_pi*vpi      ("—" in Table 2)
        -0.099259,   # c25 = Tri*vpi
        -0.153584,   # c26 = omega_ri*vpi
        -0.003636,   # c27 = NDW*vpi
        1.251117,    # c28 = vpi*vpi
        -0.029306,   # c29 = Tpi*vri
        -0.143837,   # c30 = omega_pi*vri
        0.045925,    # c31 = Tri*vri
        0.206360,    # c32 = omega_ri*vri
        0.038727,    # c33 = NDW*vri
        0.0,         # c34 = vpi*vri            ("—" in Table 2)
        -0.771781,   # c35 = vri*vri
    ],
    dtype=np.float64,
)

RS_COEFF_OMEGA_PO: np.ndarray = np.array(
    [
        1.576247,    # c0  = 1
        0.052344,    # c1  = Tpi
        0.553203,    # c2  = omega_pi
        -0.109768,   # c3  = Tri
        0.438832,    # c4  = omega_ri
        -0.053857,   # c5  = NDW
        0.844049,    # c6  = vpi
        -0.678296,   # c7  = vri
        0.000547,    # c8  = Tpi*Tpi
        -0.000864,   # c9  = Tpi*omega_pi
        0.014885,    # c10 = omega_pi*omega_pi
        0.0,         # c11 = Tpi*Tri             ("—" in Table 2)
        -0.003690,   # c12 = omega_pi*Tri
        0.0,         # c13 = Tri*Tri             ("—" in Table 2)
        0.001245,    # c14 = Tpi*omega_ri
        0.001774,    # c15 = omega_pi*omega_ri
        -0.002015,   # c16 = Tri*omega_ri
        -0.003169,   # c17 = omega_ri*omega_ri
        0.001117,    # c18 = Tpi*NDW
        -0.008858,   # c19 = omega_pi*NDW
        0.000449,    # c20 = Tri*NDW
        0.002857,    # c21 = omega_ri*NDW
        0.002680,    # c22 = NDW*NDW
        -0.019347,   # c23 = Tpi*vpi
        0.0,         # c24 = omega_pi*vpi       ("—" in Table 2)
        0.016215,    # c25 = Tri*vpi
        0.061765,    # c26 = omega_ri*vpi
        -0.017701,   # c27 = NDW*vpi
        -0.148954,   # c28 = vpi*vpi
        0.008084,    # c29 = Tpi*vri
        0.079661,    # c30 = omega_pi*vri
        -0.011551,   # c31 = Tri*vri
        -0.103681,   # c32 = omega_ri*vri
        -0.009827,   # c33 = NDW*vri
        -0.011151,   # c34 = vpi*vri
        0.206384,    # c35 = vri*vri
    ],
    dtype=np.float64,
)


def build_rs_terms(
    Tpi: ArrayLike,
    omega_pi: ArrayLike,
    Tri: ArrayLike,
    omega_ri: ArrayLike,
    NDW: ArrayLike,
    vpi: ArrayLike,
    vri: ArrayLike,
) -> np.ndarray:
    """
    Build the (n_samples, 36) RS feature matrix for paper Eq. (3).

    Column ordering follows c0 ~ c35 exactly as defined above. Scalar inputs
    (single-point validation) are promoted to length-1 arrays, so the returned
    matrix is (n_samples, 36) in every case.
    """
    # Promote scalars to 1-D arrays and ensure float64 throughout.
    Tpi = np.atleast_1d(np.asarray(Tpi, dtype=np.float64))
    omega_pi = np.atleast_1d(np.asarray(omega_pi, dtype=np.float64))
    Tri = np.atleast_1d(np.asarray(Tri, dtype=np.float64))
    omega_ri = np.atleast_1d(np.asarray(omega_ri, dtype=np.float64))
    NDW = np.atleast_1d(np.asarray(NDW, dtype=np.float64))
    vpi = np.atleast_1d(np.asarray(vpi, dtype=np.float64))
    vri = np.atleast_1d(np.asarray(vri, dtype=np.float64))

    terms = np.column_stack(
        [
            np.ones_like(Tpi, dtype=np.float64),          # c0  = 1
            Tpi,                                          # c1
            omega_pi,                                     # c2
            Tri,                                          # c3
            omega_ri,                                     # c4
            NDW,                                          # c5
            vpi,                                          # c6
            vri,                                          # c7
            Tpi * Tpi,                                    # c8
            Tpi * omega_pi,                               # c9
            omega_pi * omega_pi,                          # c10
            Tpi * Tri,                                    # c11
            omega_pi * Tri,                               # c12
            Tri * Tri,                                    # c13
            Tpi * omega_ri,                               # c14
            omega_pi * omega_ri,                          # c15
            Tri * omega_ri,                               # c16
            omega_ri * omega_ri,                          # c17
            Tpi * NDW,                                    # c18
            omega_pi * NDW,                               # c19
            Tri * NDW,                                    # c20
            omega_ri * NDW,                               # c21
            NDW * NDW,                                    # c22
            Tpi * vpi,                                    # c23
            omega_pi * vpi,                               # c24
            Tri * vpi,                                    # c25
            omega_ri * vpi,                               # c26
            NDW * vpi,                                    # c27
            vpi * vpi,                                    # c28
            Tpi * vri,                                    # c29
            omega_pi * vri,                               # c30
            Tri * vri,                                    # c31
            omega_ri * vri,                               # c32
            NDW * vri,                                    # c33
            vpi * vri,                                    # c34
            vri * vri,                                    # c35
        ]
    )
    return np.asarray(terms, dtype=np.float64)


def rs_group_a(
    Tpi: ArrayLike,
    omega_pi: ArrayLike,
    Tri: ArrayLike,
    omega_ri: ArrayLike,
    NDW: ArrayLike,
    vpi: ArrayLike,
    vri: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate the Group A Response Surface model (paper Table 2 / Eq. (3)).

    Returns (Tpo, omega_po) via a single vectorized matrix multiply:
        Y = terms @ coeffs
    No per-sample Python loop, no added noise, no clipping.
    """
    terms = build_rs_terms(Tpi, omega_pi, Tri, omega_ri, NDW, vpi, vri)
    Tpo = terms @ RS_COEFF_TPO
    omega_po = terms @ RS_COEFF_OMEGA_PO
    return Tpo, omega_po


def validate_rs_group_a() -> None:
    """
    Single-point sanity check of the RS model against the paper's coefficients.

    For the reference input
        Tpi=30.0, omega_pi=12.0, Tri=80.0, omega_ri=10.0,
        NDW=20.0, vpi=2.5, vri=2.5
    the expected outputs are approximately
        Tpo      = 55.907557 °C
        omega_po = 3.41783425 g/kg

    If this fails, the c0~c35 <-> term mapping is wrong (do NOT change the
    expected values to "fix" it).
    """
    Tpo, omega_po = rs_group_a(
        Tpi=30.0,
        omega_pi=12.0,
        Tri=80.0,
        omega_ri=10.0,
        NDW=20.0,
        vpi=2.5,
        vri=2.5,
    )

    expected_tpo = 55.907557
    expected_omega_po = 3.41783425

    print("RS single-point validation:")
    print(f"  Tpo      = {Tpo.item():.9f}   (expected ~{expected_tpo})")
    print(f"  omega_po = {omega_po.item():.9f}   (expected ~{expected_omega_po})")

    np.testing.assert_allclose(Tpo, expected_tpo, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(omega_po, expected_omega_po, rtol=1e-6, atol=1e-6)
    print("  -> PASSED")


def generate_synthetic_data(
    n_samples: int = 32975,
    random_seed: int = 42,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Generate an RS-based synthetic dataset using paper Table 2's Group A model.

    Inputs are sampled uniformly within the Table 1 ranges (reproducibly via
    `random_seed`); outputs are the exact RS model evaluation (no noise, no
    clipping). The same inputs therefore always produce the same outputs.

    Args:
        n_samples: Number of samples (default 32975, matching paper size).
        random_seed: Random seed for reproducibility.
        output_path: If provided, save CSV to this path.

    Returns:
        DataFrame with INPUT_COLS + OUTPUT_COLS columns.
    """
    rng = np.random.default_rng(random_seed)

    # Sample inputs uniformly within the paper's Table 1 ranges.
    X = np.zeros((n_samples, len(INPUT_COLS)), dtype=np.float64)
    for i, col in enumerate(INPUT_COLS):
        lo, hi = INPUT_RANGES[col]
        X[:, i] = rng.uniform(lo, hi, size=n_samples)

    Tpi, omega_pi, Tri, omega_ri, NDW, vpi, vri = [X[:, i] for i in range(7)]

    # Pure RS evaluation: Y = f_RS(X), deterministic, no noise / no clipping.
    Tpo, omega_po = rs_group_a(Tpi, omega_pi, Tri, omega_ri, NDW, vpi, vri)

    Y = np.column_stack([Tpo, omega_po])
    df = pd.DataFrame(
        np.column_stack([X, Y]),
        columns=INPUT_COLS + OUTPUT_COLS,
    )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False, float_format="%.6f")
        print(f"Synthetic data saved to: {output_path}")

    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate an RS-based synthetic dataset for Group A using the "
            "paper Table 2 response surface model."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--n-samples", type=int, default=32975,
        help="Number of samples (default: 32975).",
    )
    parser.add_argument(
        "--output", type=str, default="data/synthetic_group_a.csv",
        help="Output CSV file path.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("RS-based Synthetic Data Generator for Group A")
    print("=" * 60)
    print(f"  Samples: {args.n_samples}")
    print(f"  Seed: {args.seed}")
    print(f"  Output: {args.output}")
    print()
    print("  Model:  paper Table 2 Group A response surface (Eq. 3)")
    print("  Inputs: uniformly sampled in paper Table 1 ranges")
    print()
    print("[!] NOTE:")
    print("  This is an RS-BASED SYNTHETIC DATASET, NOT the paper's original")
    print("  Novelaire data. It re-generates new data from the published RS")
    print("  model and should not be described as a reproduction of the")
    print("  original 32,975 measurements.")
    print()

    validate_rs_group_a()
    print()

    df = generate_synthetic_data(
        n_samples=args.n_samples,
        random_seed=args.seed,
        output_path=Path(args.output),
    )

    print(f"\nData statistics:")
    for col in INPUT_COLS + OUTPUT_COLS:
        print(f"  {col:12s}: min={df[col].min():10.4f}  max={df[col].max():10.4f}"
              f"  mean={df[col].mean():10.4f}  std={df[col].std():10.4f}")


if __name__ == "__main__":
    main()
