"""Draw protocol schematic from the conference sources and author-confirmed correction.
Box widths are not proportional to duration. Actual acclimation: 300 s (author
confirmation); archived application programmed 150 s (reported discrepancy).
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT=Path(__file__).resolve().parents[1]  # study folder
fig, ax=plt.subplots(figsize=(6.55,3.0))
ax.set(xlim=(0, 100), ylim=(0, 100)); ax.axis('off')
plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
def box(x,y,w,h, label, fc='#F0F3F5', ec='#70808D', size=8.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.25,rounding_size=1.1', facecolor=fc,edgecolor=ec,linewidth=.8))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=size,color='#162D3B')
def arrow(a,b):
    ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#647481','lw':.9,'shrinkA':0,'shrinkB':0})
ax.text(50,97,'40 participants · one visit each · schedule-balanced allocation',ha='center',va='center',fontsize=10,weight='bold',color='#162D3B')
box(4,78,44,12,'Red ambient lighting · n = 20',fc='#F8E8E6',ec='#B45A50')
box(52,78,44,12,'Blue ambient lighting · n = 20',fc='#E6EFF8',ec='#4C78A8')
ax.text(50,71,'Same fixed sequence in both groups',ha='center',va='center',fontsize=8.5)
for i,(x,w,label) in enumerate([(2,29,'Entry survey\n≈120 s'),(35,30,'Acclimation\n300 s*'),(69,29,'Eyes-open baseline\n300 s')]):
    box(x,48,w,16,label)
arrow((31,56),(35,56));arrow((65,56),(69,56))
ax.plot([83.5,83.5,14.5],[48,42,42],color='#647481',lw=.9);arrow((14.5,42),(14.5,35))
for x,w,label,fc,ec in [(2,25,'Verbal-semantic\n10 Hz · 10 × 60 s','#E6EFF8','#4C78A8'),(30,18,'Post-task\nsurvey 1\n≈240 s','#F0F3F5','#70808D'),(51,25,'Visuospatial\n40 Hz · 10 × 60 s','#FBF0DD','#B98236'),(79,19,'Post-task\nsurvey 2\n≈240 s','#F0F3F5','#70808D')]:
    box(x,15,w,20,label,fc,ec,8)
for a,b in [(27,30),(48,51),(76,79)]: arrow((a,25),(b,25))
ax.text(50,6,'*Actual duration confirmed by author; archived software setting: 150 s.',ha='center',fontsize=8,color='#354D5B')
fig.subplots_adjust(left=.015,right=.985,top=.99,bottom=.015)
for ext in ('png','pdf'):fig.savefig(ROOT/'figures'/f'figure1.{ext}',dpi=350,bbox_inches='tight',pad_inches=.08)
