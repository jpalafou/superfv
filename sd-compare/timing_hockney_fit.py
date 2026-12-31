"""Fit sine-wave throughputs and normalize all measurements by unlimited FV4."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit


def hockney(n, t0, rate_inf):
    return n**2 / (t0 + n**2 / rate_inf)


def fit_hockney(n, rate):
    # Weight by relative error so small grids contribute to the latency estimate.
    params, _ = curve_fit(
        hockney,
        n,
        rate,
        p0=((n**2 / rate).min(), rate.max()),
        sigma=rate,
        bounds=(0, np.inf),
        x_scale="jac",
    )
    return params


def main():
    output_dir = Path("out/timing")
    measurements = {}
    schemes = (("FV", 3), ("SD", 3), ("FV", 7), ("SD", 7))
    for mode, suffix in (("Unlimited", "_unlimited"), ("MOOD", "")):
        data = np.genfromtxt(
            output_dir / f"timing_results{suffix}.csv",
            delimiter=",",
            names=True,
            dtype=None,
            encoding="utf-8",
        )
        for scheme, p in schemes:
            name = f"{scheme}{p + 1}"
            rows = data[(data["scheme"] == scheme) & (data["p"] == p)]
            rows.sort(order="NDOF")
            n, rate = rows["NDOF"], rows["update_rate"]
            measurements[mode, name] = n, rate
            t0, rate_inf = fit_hockney(n, rate)
            print(f"{mode} {name}: t0 = {t0:.5g} s, R_inf = {rate_inf:.5g} DOF/s")

            if (mode, name) == ("Unlimited", "FV4"):
                baseline = t0, rate_inf

    n, rate = measurements["Unlimited", "FV4"]
    grid = np.geomspace(n.min(), n.max(), 300)
    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    ax.set(xlabel="NDOF", ylabel="DOF updates / s", yscale="log")
    ax.set_xscale("log", base=2)
    ax.grid(which="both")
    ax.plot(n, rate, "o", label="FV4 unlimited")
    ax.plot(grid, hockney(grid, *baseline), label="Hockney fit")
    ax.legend()
    fig.savefig(output_dir / "hockney_fit.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.set(xlabel="NDOF", ylabel="Throughput / FV4 unlimited fit")
    ax.set_xscale("log", base=2)
    ax.grid(which="both")
    handles = []
    for i, (scheme, p) in enumerate(schemes):
        name = f"{scheme}{p + 1}"
        marker = "o" if scheme == "FV" else "s"
        for mode, style, face in (("Unlimited", "-", "auto"), ("MOOD", "--", "white")):
            n, rate = measurements[mode, name]
            ax.plot(
                n,
                rate / hockney(n, *baseline),
                style,
                color=f"C{i}",
                marker=marker,
                markerfacecolor=face,
            )
        handles.append(Line2D([], [], color=f"C{i}", marker=marker, label=name))
    ax.set_ylim(bottom=0)
    handles.extend(
        [
            Line2D([], [], color="0.25", label="Unlimited"),
            Line2D([], [], color="0.25", ls="--", mfc="white", label="MOOD"),
        ]
    )
    fig.legend(handles=handles, loc="outside lower center", ncols=6)
    fig.savefig(output_dir / "hockney_throughput.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
