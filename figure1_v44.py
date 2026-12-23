import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,ax=plt.subplots(figsize=(6.7,7.2))
ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
boxes=[
(.02,.77,.46,.20,'TCGA-CESC','304 discovery tumours\n56 hotspots, 182 strict references\n42 amplification-only, 24 other'),
(.52,.77,.46,.20,'PUMC','139 tumour barcodes\n135 RNA, 134 complete age\n118 comparison: 31 / 87'),
(.02,.53,.46,.19,'CN-CC','64 RNA comparison\n10 hotspot carriers\nExploratory transfer'),
(.52,.53,.46,.19,'Ojesina','74 evaluable tumours\n8 hotspots, 66 references\nExploratory transfer'),
(.02,.16,.46,.32,'PUMC analyses','PC1 / ranks: n = 118\nProtein: TMT n = 115\nDIA n = 118\nPhosphoproteome: n = 117\nPFS: 133, 30 events'),
(.52,.16,.46,.32,'Other analyses','TCGA PFI: 291, 71 events\nCGCI: exploratory OS\nSingle-cell: 12 patients\nDepMap: 2 helical-mutant\ncervical cell lines')]
for x,y,w,h,title,body in boxes:
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008',facecolor='#F1F6F7',edgecolor='#246576',linewidth=1.2))
 ax.text(x+.018,y+h-.028,title,weight='bold',fontsize=10,va='top',color='#173F4B')
 ax.text(x+.018,y+h-.070,body,va='top',linespacing=1.45,fontsize=8.6)
ax.text(.5,.075,'Cohort frames differ by assay and available covariates.',ha='center',fontsize=8,color='#334750')
fig.subplots_adjust(left=.025,right=.975,top=.98,bottom=.04)
from pathlib import Path
Path('revision_v44/figures').mkdir(parents=True,exist_ok=True)
fig.savefig('revision_v44/figures/Figure1.png',dpi=300,facecolor='white')
plt.close(fig)
