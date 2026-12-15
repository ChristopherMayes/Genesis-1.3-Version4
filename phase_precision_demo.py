#!/usr/bin/env python3
"""
Compare two genesis4 executables on Example1-SteadyState.

    python3 phase_precision_demo.py <genesis4 A> <genesis4 B> <examples/Example1-SteadyState> [workdir]

Case 1: Example1 with a planar undulator and a third-harmonic field that starts at zero power.
Case 2: Example1 as shipped, at current = 3000 A and at 3000 * (1 +- eps), eps = 1e-12 ... 1e-6.
Writes third_harmonic.png, current_response.png and fundamental_difference.png to the work directory.
Needs numpy, h5py and matplotlib.
"""
import pathlib
import subprocess
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXE = {"master": sys.argv[1], "proposed": sys.argv[2]}
EXAMPLE = pathlib.Path(sys.argv[3])
WORK = pathlib.Path(sys.argv[4] if len(sys.argv) > 4 else "phase_precision_demo")
COLOR = {"master": "#257de0", "proposed": "#f47230"}
STEPS = (1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6)
Z_RESPONSE = (4.0, 12.0, 24.0)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

DARK_HARMONIC = """
&field
harm=3
power=0
dgrid=2.000000e-04
ngrid=255
waist_size=30e-6
accumulate=true
&end
"""


def run(exe, name, lattice, deck):
    """Run one input file in its own directory and return z, the output file's path."""
    wd = WORK / name
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "Example1.lat").write_text(lattice)
    (wd / "Example1.in").write_text(deck)
    done = subprocess.run([exe, "Example1.in"], cwd=wd, capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"{exe} failed in {wd}:\n{done.stdout[-2000:]}")
    return wd / "Example1.out.h5"


def read(path, *names):
    with h5py.File(path, "r") as f:
        return [f[n][()].ravel() for n in names]


def style(ax):
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=10)


def main():
    lattice = (EXAMPLE / "Example1.lat").read_text()
    deck = (EXAMPLE / "Example1.in").read_text()
    assert "current=3000" in deck and "helical= True" in lattice and "&beam" in deck
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left"})

    # Case 1: the dark third harmonic.
    planar = lattice.replace("helical= True", "helical= False")
    with_h3 = deck.replace("&beam", DARK_HARMONIC.lstrip("\n") + "\n&beam", 1)
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    print("case 1: third-harmonic power [W]")
    curves = {}
    for tag, exe in EXE.items():
        out = run(exe, f"h3_{tag.replace(' ', '_')}", planar, with_h3)
        z, p3, b = read(out, "Lattice/zplot", "Field3/power", "Beam/bunching")
        n = min(len(z), len(p3))
        curves[tag] = (z[:n], p3[:n], b[:n])
        ok = p3[:n] > 0
        ax.semilogy(z[:n][ok], p3[:n][ok], color=COLOR[tag], linewidth=2, label=tag, solid_capstyle="round")
    z = curves["master"][0]
    print("     z [m]   bunching    " + "   ".join(f"{t:>12s}" for t in EXE))
    for zz in (0.045, 1, 4, 8, 12, 16, 20, 24, 36, 48, z[-1]):
        i = int(np.argmin(abs(z - zz)))
        print(f"  {z[i]:8.3f}   {curves['master'][2][i]:.1e}    " + "   ".join(f"{curves[t][1][i]:12.4e}" for t in EXE))
    i4 = int(np.argmin(abs(z - 4.0)))
    for tag, dy in (("master", 12), ("proposed", -18)):
        ax.annotate(tag, (z[i4], curves[tag][1][i4]), xytext=(10, dy), textcoords="offset points",
                    color=INK, fontsize=10, va="center")
    ax.set_xlabel("z [m]")
    ax.set_ylabel("third-harmonic power [W]")
    ax.set_title("Example1, planar undulator, third harmonic starting at zero power")
    ax.set_xlim(0, z[-1])
    style(ax)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(WORK / "third_harmonic.png")
    plt.close(fig)

    # Case 2: the response of the power to the current.
    def with_current(value):
        return deck.replace("current=3000", f"current={value!r}")
    resp, base = {}, {}
    for tag, exe in EXE.items():
        key = tag.replace(" ", "_")
        z, p0 = read(run(exe, f"cur_{key}_0", lattice, with_current(3000.0)), "Lattice/zplot", "Field/power")
        rows = []
        for k, eps in enumerate(STEPS):
            (pp,) = read(run(exe, f"cur_{key}_p{k}", lattice, with_current(3000.0 * (1 + eps))), "Field/power")
            (pm,) = read(run(exe, f"cur_{key}_m{k}", lattice, with_current(3000.0 * (1 - eps))), "Field/power")
            rows.append((pp - pm) / (2 * p0 * eps))
        resp[tag], base[tag] = np.array(rows), p0
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), dpi=150)
    for ax, zz in zip(axes, Z_RESPONSE):
        i = int(np.argmin(abs(z - zz)))
        print(f"case 2: (P(+eps) - P(-eps)) / (2 P eps) at z = {z[i]:.2f} m")
        for k, eps in enumerate(STEPS):
            print(f"  {eps:.0e}   " + "   ".join(f"{resp[t][k, i]:+9.4f}" for t in EXE))
        for tag in EXE:
            ax.semilogx(STEPS, resp[tag][:, i], color=COLOR[tag], linewidth=2, marker="o", markersize=8,
                        markeredgecolor="white", markeredgewidth=2, label=tag)
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_title(f"z = {z[i]:.0f} m")
        ax.set_xlabel("relative step of the current, eps")
        style(ax)
    axes[0].set_ylabel("(P(+eps) − P(−eps)) / (2 P eps)")
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle("Example1: response of the power to a change of the beam current", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(WORK / "current_response.png")
    plt.close(fig)

    # The change of the fundamental between the two executables, Example1 as shipped.
    a, b = base["master"], base["proposed"]
    rel = np.abs(b - a) / a
    print(f"Example1 final power: {a[-1]:.7e} W and {b[-1]:.7e} W, relative change {rel[-1]:.2e}; "
          f"largest along the line {rel.max():.2e} at z = {z[int(rel.argmax())]:.2f} m")
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ok = rel > 0
    ax.semilogy(z[ok], rel[ok], color=COLOR["master"], linewidth=2)
    ax.set_xlabel("z [m]")
    ax.set_ylabel("|P(proposed) − P(master)| / P")
    ax.set_title("Example1 as shipped: change of the radiation power")
    ax.set_xlim(0, z[-1])
    style(ax)
    fig.tight_layout()
    fig.savefig(WORK / "fundamental_difference.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
