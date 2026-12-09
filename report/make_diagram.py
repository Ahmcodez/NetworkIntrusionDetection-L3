"""Draws the layer-by-layer architecture diagram with tensor shapes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(10, 3.9))
ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")


def box(x, y, w, h, text, fc="#dbe5f1", fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25", fc=fc, ec="#333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(x1, y1, x2, y2, **kw):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=0.9, **kw))


box(1, 16, 9, 8, "Input\n(B, 121)", "#e8f0d8")
box(13, 16, 12, 8, "Dense 128\nBN + ReLU\n(B, 128)")
arrow(10.3, 20, 12.7, 20); arrow(25.3, 20, 28, 20)
# three residual SE blocks drawn once as an expanded block
ax.add_patch(FancyBboxPatch((28, 4), 44, 32, boxstyle="round,pad=0.3", fc="none", ec="#888", ls="--"))
ax.text(50, 37.3, "Residual SE block  x 3   (shape (B, 128) throughout)", ha="center", fontsize=8, weight="bold")
box(30, 24, 10, 8, "Dense 128\nBN, ReLU\nDropout 0.3")
box(42, 24, 10, 8, "Dense 128\nBN")
box(54, 24, 16, 8, "SE attention\nDense 32 > ReLU\nDense 128 > sigmoid\n(B,128) x gate", "#fde9d9")
arrow(40.3, 28, 41.7, 28); arrow(52.3, 28, 53.7, 28)
box(54, 8, 16, 8, "Add (skip path)\n+ ReLU  (B, 128)", "#fde9d9")
arrow(62, 23.7, 62, 16.4)
ax.annotate("", xy=(54, 12), xytext=(28.2, 20), arrowprops=dict(arrowstyle="-|>", lw=0.9, ls="--",
            connectionstyle="angle,angleA=0,angleB=90,rad=0", color="tab:red"))
ax.text(34, 11, "identity skip", color="tab:red", fontsize=7)
arrow(70.3, 12, 74, 20)
box(75, 16, 10, 8, "Dense 64\nDropout\n(B, 64)")
arrow(72.3, 20, 74.7, 20)
box(88, 16, 11, 8, "Dense 5\nSoftmax\n(B, 5)", "#e8f0d8")
arrow(85.3, 20, 87.7, 20)
ax.text(50, 0.8, "Trained with Class-Balanced Focal Loss  FL = - alpha_c (1 - p_t)^2 log p_t   |   151,909 parameters",
        ha="center", fontsize=8)
fig.savefig("experiments/architecture_diagram.png", dpi=200, bbox_inches="tight")
