from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).parent
BLUE, ORANGE, PURPLE, INK = '#eaf1f8', '#fff0d8', '#eee8f6', '#26364a'
plt.rcParams['font.family'] = 'DejaVu Sans'

def canvas(h):
    fig, ax = plt.subplots(figsize=(10, h))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0,10), ylim=(0,h)); ax.axis('off')
    return fig, ax

def box(ax, x,y,w,h,label,color=BLUE,fs=12):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.035,rounding_size=0.07',facecolor=color,edgecolor=INK,linewidth=1))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=fs,color=INK,linespacing=1.25)

def arrow(ax, points, dashed=False):
    for a,b in zip(points[:-2],points[1:-1]):
        ax.plot([a[0],b[0]],[a[1],b[1]],color=INK,lw=1.2,ls='--' if dashed else '-')
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=11,color=INK,lw=1.2,linestyle='--' if dashed else '-'))

fig,ax=canvas(3.65)
box(ax,.12,1.35,1.48,.8,'Training images\nDetect + crop',fs=12)
box(ax,2.0,2.45,1.5,.65,'512 × 512',fs=13)
box(ax,3.9,2.3,2.55,.95,'Teacher: Fast SAM 3D Body\nAll weights frozen',fs=11.5)
box(ax,6.85,2.35,1.55,.85,'Cached 3D\njoint targets',fs=12)
box(ax,2.0,.85,1.5,.8,'448 × 448\nor 384 × 384',fs=12)
box(ax,3.9,.85,1.95,.8,'Student encoder\n+ decoder: frozen',fs=11.5)
box(ax,6.25,.85,1.55,.8,'Pose head\nTRAINABLE',ORANGE,12)
box(ax,8.2,.85,1.6,.8,'Predicted\n3D joints',fs=12)
box(ax,8.7,2.35,1.1,.85,'Joint\nloss',PURPLE,12)
arrow(ax,[(1.6,1.75),(1.78,1.75),(1.78,2.775),(2,2.775)])
arrow(ax,[(1.78,1.75),(1.78,1.25),(2,1.25)])
for pts in [[(3.5,2.775),(3.9,2.775)],[(6.45,2.775),(6.85,2.775)],[(8.4,2.775),(8.7,2.775)],[(3.5,1.25),(3.9,1.25)],[(5.85,1.25),(6.25,1.25)],[(7.8,1.25),(8.2,1.25)],[(9,1.65),(9,2.35)]]: arrow(ax,pts)
arrow(ax,[(9.5,2.35),(9.5,1.98),(7.025,1.98),(7.025,1.65)],True)
ax.text(7.9,2.07,'Head update only',ha='center',fontsize=10.5,color=INK)
ax.text(5,.34,'Same pretrained checkpoint • Matched person crops • Proposed training setup',ha='center',fontsize=11,color=INK)
fig.savefig(OUT/'figure-1-training.png',dpi=240,facecolor='white'); plt.close(fig)

fig,ax=canvas(1.55)
labels=['RGB video\nExtract frames','Detect people\n+ crop','Resize to\nlower resolution','Fine-tuned\nFast SAM 3D Body','3D pose per\nperson / frame']
xs=[.1,2.1,4.1,6.1,8.1]
for i,(x,label) in enumerate(zip(xs,labels)):
    box(ax,x,.55,1.78,.8,label,ORANGE if i==3 else BLUE,11.5)
    if i: arrow(ax,[(xs[i-1]+1.78,.95),(x,.95)])
ax.text(5,.17,'Teacher is absent at inference • Temporal smoothing and robot retargeting are outside this pipeline',ha='center',fontsize=10.3,color=INK)
fig.savefig(OUT/'figure-2-inference.png',dpi=240,facecolor='white'); plt.close(fig)
