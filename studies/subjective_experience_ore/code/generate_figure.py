"""Reproduce Figure 2 from the author-reported aggregate data, not participant data."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[1]  # study folder
with (ROOT / 'results' / 'reported_aggregates.csv').open(encoding='utf-8', newline='') as f:
    data = list(csv.DictReader(f))
assert len(data)==9
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'pdf.fonttype':42, 'svg.fonttype':'none'})
fig, axs = plt.subplots(3, 1, figsize=(6.55, 5.2), gridspec_kw={'height_ratios':[4,2,3]})
for ax, subset, heading, xlim, ticks in [
 (axs[0],data[:4],'A   Task-state ratings (reported means)',(1,9),range(1,10)),
 (axs[1],data[4:6],'B   Acoustic ratings',(1,5),range(1,6)),
 (axs[2],data[6:],'C   Acoustic appraisal and preference',(0,40),range(0,41,10))]:
    yy=np.arange(len(subset))[::-1]
    a=np.array([float(r['block_1']) for r in subset]); b=np.array([float(r['block_2']) for r in subset]);
    for i, (x1,x2) in enumerate(zip(a,b)):
        assert xlim[0]<=x1<=xlim[1] and xlim[0]<=x2<=xlim[1]
    ax.scatter(a,yy+0.12,label='Block 1',marker='o',s=30,zorder=3)
    ax.scatter(b,yy-0.12,label='Block 2',marker='D',s=30,zorder=3)
    labels=[r['outcome'].replace('Dissatisfied / strongly dissatisfied','Dissatisfied / strongly\ndissatisfied') for r in subset]
    if ax is axs[0]:
        labels=['Engagement (1–9)', 'Focus (1–7)', 'Overall relaxation/\nalertness (1–9)', 'Task difficulty (1–9)']
        # Shade scores outside the focus item range, without normalizing any score.
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((7, yy[1]-.46), 2, .92, facecolor='0.90', edgecolor='none', zorder=0))
        assert 1 <= a[1] <= 7 and 1 <= b[1] <= 7
    ax.set(yticks=yy,yticklabels=labels,xlim=xlim,xticks=list(ticks),ylim=(-.52,len(subset)-.48))
    ax.set_title(heading,loc='left',fontweight='bold',pad=5)
    ax.set_xlabel('Participants (reported count of 40)' if ax is axs[2] else ('Mean questionnaire score (item-specific range)' if ax is axs[0] else 'Mean questionnaire score (1–5)'))
    ax.grid(axis='x',alpha=.2,zorder=0); ax.tick_params(axis='y',length=0)
    ax.spines[['top','right','left']].set_visible(False)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.66,.995))
fig.subplots_adjust(left=.39,right=.97,top=.88,bottom=.105,hspace=.98)
fig.text(.03,.012,'Shading marks values outside the permitted focus scale.',fontsize=7.5)
for ext in ('png','pdf'):
    fig.savefig(ROOT / 'figures' / f'figure2.{ext}', dpi=350, bbox_inches='tight',pad_inches=.08)
