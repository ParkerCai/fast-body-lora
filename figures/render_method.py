"""Draw the final method: pose-output distillation through encoder LoRA."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).parent
BLUE, ORANGE, PURPLE, INK = '#eaf1f8', '#fff0d8', '#eee8f6', '#26364a'
plt.rcParams['font.family'] = 'DejaVu Sans'
H = 3.95


def box(ax, x, y, w, h, label, color=BLUE, fs=11.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.035,rounding_size=0.07',
                                facecolor=color, edgecolor=INK, linewidth=1))
    ax.text(x + w / 2, y + h / 2, label, ha='center', va='center', fontsize=fs, color=INK, linespacing=1.25)


def arrow(ax, points, dashed=False):
    style = '--' if dashed else '-'
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1.2, ls=style)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>', mutation_scale=11,
                                 color=INK, lw=1.2, linestyle=style))


fig, ax = plt.subplots(figsize=(10, H))
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set(xlim=(0, 10), ylim=(0, H))
ax.axis('off')

# Shared input
box(ax, .12, 1.75, 1.48, .8, '3DPW train frame\nPerson crop', fs=10.5)

# Teacher row (top)
box(ax, 2.0, 2.75, 1.5, .65, '512 × 512', fs=13)
box(ax, 3.9, 2.6, 2.55, .95, 'Teacher: Fast SAM 3D Body\nAll weights frozen')
box(ax, 6.85, 2.65, 1.55, .85, 'Teacher\n3D keypoints')
box(ax, 8.75, 2.65, 1.1, .85, 'Pose\nloss', PURPLE, 12)

# Student row (bottom)
box(ax, 2.0, .85, 1.5, .8, '256 × 256\nor 224 × 224', fs=12)
box(ax, 3.9, .85, 2.4, .8, 'Encoder + LoRA (rank 16)\nLoRA weights TRAINABLE', ORANGE, 11)
box(ax, 6.65, .85, 1.45, .8, 'Decoder + head\nFrozen', fs=11)
box(ax, 8.45, .85, 1.4, .8, 'Student\n3D keypoints')

# Data flow
arrow(ax, [(1.6, 2.15), (1.78, 2.15), (1.78, 3.075), (2.0, 3.075)])
arrow(ax, [(1.78, 2.15), (1.78, 1.25), (2.0, 1.25)])
for pts in [[(3.5, 3.075), (3.9, 3.075)], [(6.45, 3.075), (6.85, 3.075)], [(8.4, 3.075), (8.75, 3.075)],
            [(3.5, 1.25), (3.9, 1.25)], [(6.3, 1.25), (6.65, 1.25)], [(8.1, 1.25), (8.45, 1.25)],
            [(9.55, 1.65), (9.55, 2.65)]]:
    arrow(ax, pts)

# Gradient path
arrow(ax, [(9.05, 2.65), (9.05, 2.1), (5.1, 2.1), (5.1, 1.65)], dashed=True)
ax.text(7.05, 2.19, 'Gradient updates LoRA weights only', ha='center', fontsize=10.5, color=INK)

ax.text(5, .43, 'Pose loss = L1 on hip-centred keypoints + L1 on 12 limb joints after Procrustes alignment',
        ha='center', fontsize=10.5, color=INK)
ax.text(5, .17, 'No 3DPW labels in training • 7.2M trainable weights (0.56%) • LoRA is merged into the encoder after training',
        ha='center', fontsize=10.5, color=INK)

fig.savefig(OUT / 'figure-3-final-method.png', dpi=240, facecolor='white')
plt.close(fig)
