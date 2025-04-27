import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

# ── global font ────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.titlesize": 14, "axes.labelsize": 14,
    "xtick.labelsize": 13, "ytick.labelsize": 13,
})

fig, ax = plt.subplots(figsize=(6.4, 4.2))

# ── axes & limits ──────────────────────────────────────────────
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(3e-5, 1)          # 30 µm … 1 m (small left gap)
ax.set_ylim(1e-7, 1e-1)       # 0.1 µm … 10 cm

# major ticks (0.1 mm up)
x_ticks = np.logspace(-4, 0, 5)   # 0.1 mm … 1 m
y_ticks = np.logspace(-7, -1, 7)
ax.set_xticks(x_ticks); ax.set_yticks(y_ticks)

ax.set_xticklabels([
    r"$0.1\,\mathrm{mm}$", r"$1\,\mathrm{mm}$",
    r"$1\,\mathrm{cm}$",   r"$10\,\mathrm{cm}$", r"$1\,\mathrm{m}$"
], rotation=-30, ha="left")
ax.set_yticklabels([
    r"$0.1\,\mu\mathrm{m}$", r"$1\,\mu\mathrm{m}$",  r"$10\,\mu\mathrm{m}$",
    r"$0.1\,\mathrm{mm}$",   r"$1\,\mathrm{mm}$",    r"$1\,\mathrm{cm}$",
    r"$10\,\mathrm{cm}$"
])

ax.xaxis.set_minor_locator(plt.NullLocator())
ax.yaxis.set_minor_locator(plt.NullLocator())

for s in ax.spines.values():
    s.set_linewidth(1.5)
ax.tick_params(direction="out", length=5, width=1.3)

ax.set_xlabel("Penetration depth")
ax.set_ylabel("Resolution")

# ── modality rectangles ───────────────────────────────────────
modalities = [
    ("CT",        (0.20, 1.0), (5e-4, 2e-3), "#eedfb7", "black",      True),
    ("MRI",       (0.20, 1.0), (5e-4, 4e-3), "#fff4b0", "goldenrod",  False),
    # Ultrasound now spans 1 mm – 30 cm
    ("Ultrasound",(1e-3, 0.30),(5e-5, 3e-3), "#c9ecff", "deepskyblue",False),
    ("OCT",       (1e-4, 3e-3),(1e-6, 1e-5), "#ffd6d6", "firebrick",  False),
    ("Confocal\nMicroscopy",
                  (5e-5, 3e-4),(2e-7, 5e-7), "#d6f7d2", "green",      False),
]

for name, (x0, x1), (y0, y1), face, edge, harmful in modalities:
    rect = Rectangle((x0, y0), x1 - x0, y1 - y0,
                     linewidth=1.6, edgecolor=edge,
                     facecolor=face, alpha=0.35,
                     linestyle="--" if harmful else "-")
    ax.add_patch(rect)

    cx, cy = np.sqrt(x0 * x1), np.sqrt(y0 * y1)
    if name == "MRI":
        cy *= 1.9           # separate vertically from CT
    elif name == "CT":
        cy *= 0.75
    ax.text(cx, cy, name, ha="center", va="center",
            fontsize=11, fontweight="bold")

# ── Harm / No‑harm legend ─────────────────────────────────────
legend_harm = [
    Rectangle((0,0),1,1, facecolor="none", edgecolor="black",
              linewidth=1.5, linestyle="-",  label="No harm"),
    Rectangle((0,0),1,1, facecolor="none", edgecolor="black",
              linewidth=1.5, linestyle="--", label="Harm"),
]
ax.legend(handles=legend_harm, loc="upper left", frameon=False)

plt.tight_layout()
plt.show()
