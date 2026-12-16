#!/usr/bin/env python3
"""Generate assets/preview.png from examples/results.json.

The JSON is emitted by the Go program (`go run ./cmd/lstm train -out
examples/results.json`), so every number plotted and annotated here comes
from a real, seeded training run -- nothing is hand-entered.

Usage: python3 tools/make_preview.py
Requires: matplotlib (developed against 3.6.3).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "examples" / "results.json"
OUT = ROOT / "assets" / "preview.png"

LSTM_COLOR = "#0e7c61"
RNN_COLOR = "#d95d39"


def main() -> None:
    r = json.loads(RESULTS.read_text())
    cfg = r["config"]
    lstm, rnn = r["lstm"], r["rnn"]
    lag = r["gradient_lag_diagnostic_at_init"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)
    fig.suptitle(
        "LSTM from scratch in Go vs vanilla RNN — long-lag adding problem "
        f"(T={cfg['length']}, hidden={cfg['hidden']}, {cfg['steps']} steps x batch {cfg['batch']})",
        fontsize=12,
        fontweight="bold",
    )

    # Left: held-out MSE over training.
    for res, color, label in (
        (lstm, LSTM_COLOR, f"LSTM ({lstm['params']} params)"),
        (rnn, RNN_COLOR, f"RNN ({rnn['params']} params)"),
    ):
        steps = [h["step"] for h in res["history"]]
        mses = [h["eval_mse"] for h in res["history"]]
        ax1.plot(steps, mses, marker="o", ms=3.5, lw=2, color=color, label=label)
        ax1.annotate(
            f"{res['final_eval_mse']:.6f}",
            (steps[-1], mses[-1]),
            textcoords="offset points",
            xytext=(-58, 8 if color == LSTM_COLOR else -14),
            fontsize=10,
            fontweight="bold",
            color=color,
        )
    ax1.axhline(r["mean_baseline_mse"], color="gray", ls="--", lw=1.2,
                label=f"mean predictor ({r['mean_baseline_mse']:.4f})")
    ax1.set_yscale("log")
    ax1.set_xlabel("optimiser step")
    ax1.set_ylabel("held-out MSE (log scale)")
    ax1.set_title(f"Final MSE: LSTM {lstm['final_eval_mse']:.6f} vs RNN "
                  f"{rnn['final_eval_mse']:.6f} "
                  f"({rnn['final_eval_mse'] / lstm['final_eval_mse']:.1f}x lower)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=9, loc="lower left")

    # Right: gradient norm vs lag at initialisation (probe T=100).
    for key, color, label in (("lstm", LSTM_COLOR, "LSTM"), ("rnn", RNN_COLOR, "RNN")):
        dh = lag[key]["dh_norm_by_lag"]
        dx = lag[key]["dx_norm_by_lag"]
        lags = list(range(len(dh)))
        ax2.plot(lags, [v / dh[0] for v in dh], lw=2, color=color,
                 label=f"{label} ||dL/dh||")
        ax2.plot(lags, [v / dx[0] for v in dx], lw=1.4, ls="--", color=color,
                 label=f"{label} ||dL/dx||")
    ax2.set_yscale("log")
    ax2.set_xlabel(f"lag (steps before the end, probe T={lag['probe_length']}, at init)")
    ax2.set_ylabel("gradient norm, normalised to lag 0 (log)")
    ax2.set_title("Gradient flow at init: LSTM dh plateaus;\n"
                  "RNN gradient does not vanish at this scale")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=9, loc="lower left")

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")
    print(f"LSTM final MSE {lstm['final_eval_mse']:.6f}, "
          f"RNN final MSE {rnn['final_eval_mse']:.6f}, "
          f"baseline {r['mean_baseline_mse']:.6f}")


if __name__ == "__main__":
    main()
