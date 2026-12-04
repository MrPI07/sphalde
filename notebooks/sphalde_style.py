"""
sphalde_style.py: common style of the figures in the SPHALDE paper.

At the top of each notebook:
    import sphalde_style as sty
    sty.apply()                    # sty.apply(usetex=True) if the journal asks for it

and for each figure:
    fig, ax = sty.figure("row")    # "col" (1 panel), "row" (1x2), "grid" (2x2)
    ax.plot(x, y, **sty.model("CPL"))
    sty.save(fig, "name")          # -> ../figures/name.pdf

Everything that sets the look is defined here, so changing one value changes
all seven figures.
"""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Sizes (REVTeX: one column is 3.4 in, the two-column text width 7.0 in).
# Figures are made at their final size and inserted with
#   width=\columnwidth  ("col")   or   width=\textwidth  ("row", "grid"),
# so LaTeX does not scale them and the fonts match the text.
# ----------------------------------------------------------------------------
COL_W, TEXT_W = 3.4, 7.0
SIZES = {
    "col":  (COL_W, 2.6),        # fig:colossus, fig:scaling
    "row":  (TEXT_W, 2.7),       # fig:radiation, fig:halos_cpl, fig:pdf_cpl
    "grid": (TEXT_W, 5.0),       # fig:outputs
}
LAYOUT = {"col": (1, 1), "row": (1, 2), "grid": (2, 2)}

# ----------------------------------------------------------------------------
# Colors. Validated categorical palette: every pair of the three hues stays
# distinguishable, also under color-vision deficiency. LCDM, the reference, is
# black. Each model also has its own line style, so identity never relies on
# color alone.
# ----------------------------------------------------------------------------
INK   = "#0b0b0b"                # text and LCDM
INK2  = "#52514e"                # secondary text
REF   = "#8a8984"                # reference lines (EdS, ratio = 1)
GRID  = "#e3e2de"
SHADE = "#ecebe7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]   # blue, orange, aqua

MODELS = {
    "LCDM":       {"label": r"$\Lambda$CDM", "color": INK,       "ls": "-"},
    "wCDM":       {"label": r"$w$CDM",       "color": SERIES[0], "ls": "--"},
    "CPL":        {"label": "CPL",           "color": SERIES[1], "ls": "-."},
    "NonAbelian": {"label": "Non-Abelian",   "color": SERIES[2], "ls": (0, (1, 1.2))},
    "EdS":        {"label": "EdS",           "color": REF,       "ls": ":"},
}


def model(name, **kw):
    """plot() kwargs for a model: fixed color, line style and label."""
    m = MODELS[name]
    return {"color": m["color"], "ls": m["ls"], "label": m["label"], **kw}


def series(i, **kw):
    """plot() kwargs for series i of a figure that does not compare models
    (redshifts, mass bins, PS/ST). At most three series."""
    if i >= len(SERIES):
        raise ValueError("More than three series: use another encoding (line styles or panels).")
    return {"color": SERIES[i], **kw}


def reference(ax, y=None, x=None, **kw):
    """Thin gray horizontal (y) or vertical (x) reference line."""
    opts = {"color": REF, "lw": 0.8, "ls": "--", "zorder": 0, **kw}
    if y is not None:
        ax.axhline(y, **opts)
    if x is not None:
        ax.axvline(x, **opts)


def apply(usetex=False):
    """Paper rcParams: font sizes matched to REVTeX text (10 pt; captions 9 pt)."""
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "text.usetex": usetex,
        "font.size": 12,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "legend.handlelength": 2.6,
        "lines.linewidth": 1.4,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.4,
        "axes.axisbelow": True,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "figure.constrained_layout.use": True,
    })


def figure(kind="col", **kw):
    """Figure at its final size in the paper: 'col', 'row' or 'grid'."""
    nr, nc = LAYOUT[kind]
    return plt.subplots(nr, nc, figsize=SIZES[kind], **kw)


def panel_labels(axes):
    """Labels (a), (b), ... above each panel, left-aligned so they do not cover curves."""
    for i, a in enumerate(np.ravel(axes)):
        a.set_title(f"({chr(97 + i)})", loc="left", fontsize=8.5, color=INK, pad=3)


def save(fig, name, figdir=os.path.join("..", "figures")):
    """Save ../figures/<name>.pdf (vector) and return its path."""
    os.makedirs(figdir, exist_ok=True)
    path = os.path.join(figdir, f"{name}.pdf")
    fig.savefig(path)
    return path


# ----------------------------------------------------------------------------
# Preview: `python sphalde_style.py` draws a sample figure with the colors,
# line styles and sizes, without opening the notebooks.
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    apply()
    z = np.linspace(0, 5, 200)
    fig, ax = figure("row")
    for i, name in enumerate(["LCDM", "wCDM", "CPL", "NonAbelian"]):
        ax[0].plot(z, 1 - 0.02*(i + 1)*np.exp(-z), **model(name))
    reference(ax[0], y=1.0)
    ax[0].set_xlabel(r"$z$"); ax[0].set_ylabel(r"$\delta_c(z)/\delta_c^{\rm EdS}$")
    ax[0].legend(loc="lower right")
    for i in range(3):
        ax[1].plot(z, np.exp(-(z - 1.5*i)**2), **series(i, ls=("-", "--", "-.")[i]), label=f"series {i+1}")
    ax[1].set_xlabel(r"$z$"); ax[1].set_ylabel("series")
    ax[1].legend(loc="upper right")
    panel_labels(ax)
    out = "sphalde_style_preview.pdf"
    fig.savefig(out)
    print("SPHALDE figure style")
    print(f"  sizes (in): {SIZES}")
    print(f"  models: " + ", ".join(f"{k} {v['color']}" for k, v in MODELS.items()))
    print(f"  preview saved to {os.path.abspath(out)}")
    plt.show()
