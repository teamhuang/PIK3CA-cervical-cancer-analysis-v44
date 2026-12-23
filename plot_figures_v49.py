"""Render Figure 3 and Figure S8 from published aggregate estimates."""
import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

root=Path(__file__).resolve().parent
data=json.loads((root/'figure_aggregates_v49.json').read_text(encoding='utf8'))
out=root/'figure_output_v49';out.mkdir(exist_ok=True)
blue='#24677B';orange='#C26836';gray='#667784'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name,size):
    fig.tight_layout(pad=1.4)
    fig.savefig(out/(name+'.png'),dpi=300,facecolor='white')
    plt.close(fig)
    path=out/(name+'.png')
    with Image.open(path) as im: resized=im.resize(size,Image.Resampling.LANCZOS)
    resized.save(path,dpi=(300,300))
f,axes=plt.subplots(2,1,figsize=(6.5,6.5))
a=data['scores'];b=np.array([v['beta_per_sd'] for v in a])
lo=np.array([v['ci_lo'] for v in a]);hi=np.array([v['ci_hi'] for v in a]);y=np.arange(3)[::-1]
axes[0].errorbar(b,y,xerr=[b-lo,hi-b],fmt='o',color=blue,capsize=3)
axes[0].axvline(0,color=gray,ls='--')
axes[0].set_yticks(y,['13-gene entry score','PC1 before panel exclusion','Panel-excluded PC1'])
axes[0].set(xlabel='Difference per score SD',title='A  PUMC score contrasts')
axes[0].grid(axis='x',alpha=.18)
s=data['specs'];axes[1].plot([v['spec'] for v in s],[v['beta_per_sd'] for v in s],'o-',color=blue)
axes[1].axhline(0,color=gray,ls='--')
axes[1].scatter([8],[s[7]['beta_per_sd']],color=orange,zorder=4)
axes[1].set(xlabel='Specification',ylabel='Difference per score SD',
 title='B  Specification sensitivity\nPrimary max-|t| p = 0.073; family p = 0.041',xticks=range(1,12))
save(f,'Figure3',(1892,1889))
f,ax=plt.subplots(figsize=(7.2,3.1))
v=data['survival'];b=np.log([r['HR'] for r in v]);lo=np.log([r['lo'] for r in v]);hi=np.log([r['hi'] for r in v])
y=np.arange(len(v))[::-1]
ax.errorbar(b,y,xerr=[b-lo,hi-b],fmt='o',color=blue,capsize=3)
ax.scatter([b[0]],[y[0]],color=orange,zorder=4)
ax.axvline(0,color=gray,ls='--')
ax.set_yticks(y,['Genotype and stage adjusted','Age and histology','Strict reference only'])
ax.set(xlabel='Log hazard ratio per score SD',title='Exploratory PUMC progression-free survival')
ax.grid(axis='x',alpha=.18)
save(f,'FigureS8',(2106,871))
