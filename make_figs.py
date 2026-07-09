#!/usr/bin/env python3
"""Generate the two (synthetic) figures for dummy_grl.tex.

The data are fabricated but constructed to match the manuscript captions:
  Fig 1 - mean seasonal cycles of the SST-gradient index and alongshore wind
          stress, in phase, each normalised by its annual maximum, with shading
          for the inter-year spread; seasonal correlation > 0.9.
  Fig 2 - detrended annual-mean index vs annual-mean wind stress, coloured by
          SST anomaly; cool years on a tight regression line, warm years below.
A fixed seed makes the output reproducible.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
rng = np.random.default_rng(20260709)

plt.rcParams.update({
    "font.size": 10, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200,
})

C_INDEX = "#1f4e79"   # deep blue  - SST-gradient index
C_WIND  = "#b3402a"   # brick red  - wind stress

# ---------------------------------------------------------------------------
# Figure 1: seasonal cycles
# ---------------------------------------------------------------------------
pentad = np.arange(1, 74)                 # 73 pentads in a year
doy = pentad * 5 - 2                       # pentad centre (day of year)
years = 20

def bell(x, peak, width):
    return np.exp(-0.5 * ((x - peak) / width) ** 2)

shape_I = 0.18 + bell(doy, 196, 55)        # index peaks mid-July
shape_T = 0.18 + bell(doy, 190, 58)        # wind stress peaks slightly earlier

# 20 yearly realisations = common shape * amplitude jitter + pentad noise
I   = shape_I[None, :] * (1 + 0.13 * rng.standard_normal((years, 1))) \
      + 0.045 * rng.standard_normal((years, 73))
Tau = shape_T[None, :] * (1 + 0.13 * rng.standard_normal((years, 1))) \
      + 0.045 * rng.standard_normal((years, 73))

mI, sI = I.mean(0),  I.std(0)
mT, sT = Tau.mean(0), Tau.std(0)
nI = mI.max(); nT = mT.max()               # normalise each by its annual max
mI, sI = mI / nI, sI / nI
mT, sT = mT / nT, sT / nT

corr = np.corrcoef(mI, mT)[0, 1]

fig, ax = plt.subplots(figsize=(7.0, 3.1))
ax.fill_between(doy, mI - sI, mI + sI, color=C_INDEX, alpha=0.18, lw=0)
ax.fill_between(doy, mT - sT, mT + sT, color=C_WIND,  alpha=0.16, lw=0)
ax.plot(doy, mI, color=C_INDEX, lw=2.0, ls="-",
        label=r"SST-gradient index $\mathcal{I}$")
ax.plot(doy, mT, color=C_WIND,  lw=2.0, ls="--",
        label=r"alongshore wind stress $\tau_y$")

mstart = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
ax.set_xticks(mstart)
ax.set_xticklabels(list("JFMAMJJASOND"))
ax.set_xlim(1, 365)
ax.set_ylim(0, 1.18)
ax.set_xlabel("Month")
ax.set_ylabel("Normalised amplitude")
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.text(0.985, 0.93, f"seasonal $r = {corr:.2f}$", transform=ax.transAxes,
        ha="right", va="top", fontsize=9, color="0.25")
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_seasonal.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: interannual scatter, index vs wind stress, coloured by SST anomaly
# ---------------------------------------------------------------------------
n = 20
sst  = np.sort(rng.uniform(-0.85, 0.95, n))         # SST anomaly (K)
wind = rng.uniform(-0.34, 0.34, n)                  # wind-stress anomaly
slope_true = 2.05
index_line = slope_true * wind + 0.025 * rng.standard_normal(n)
deficit = 0.72 * np.clip(sst, 0, None)              # warm-year surface deficit
index = index_line - deficit

cool = sst < 0
p = np.polyfit(wind[cool], index[cool], 1)          # cool-year regression
xline = np.array([wind.min() - 0.03, wind.max() + 0.03])

fig, ax = plt.subplots(figsize=(5.6, 4.2))
ax.axhline(0, color="0.85", lw=0.8, zorder=0)
ax.axvline(0, color="0.85", lw=0.8, zorder=0)
ax.plot(xline, np.polyval(p, xline), color="0.35", lw=1.6, ls="-",
        zorder=1, label="cool-year regression")
vmax = np.abs(sst).max()
sc = ax.scatter(wind, index, c=sst, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                s=70, edgecolor="0.2", linewidth=0.6, zorder=3)
cb = fig.colorbar(sc, ax=ax, pad=0.02)
cb.set_label("SST anomaly (K)")
cb.outline.set_linewidth(0.6)

ax.set_xlabel(r"Annual-mean wind-stress anomaly (N m$^{-2}$)")
ax.set_ylabel(r"Annual-mean index anomaly (K)")
ax.legend(frameon=False, loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_scatter.png", bbox_inches="tight")
plt.close(fig)

print(f"fig1 seasonal correlation r = {corr:.3f}")
print(f"cool-year regression slope = {p[0]:.2f} K per (N m^-2)")
print("wrote fig1_seasonal.png and fig2_scatter.png to", OUT)
