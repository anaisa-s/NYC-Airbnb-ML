from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
out = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(8,3.8))
names=['Manhattan','Brooklyn','Queens','Bronx','Staten Island']; vals=[42,42,12,2,1]
bars=ax.barh(names[::-1],vals[::-1],color='#426b83'); ax.bar_label(bars,fmt='%d%%',padding=5); ax.set_xlim(0,49); ax.set_xlabel('Share of listings (%)'); ax.set_title('Listing supply is concentrated in Manhattan and Brooklyn',loc='left',fontsize=12); fig.tight_layout(); fig.savefig(out/'listing_share.png',dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,3.5)); data=np.array([[124,171,227,139,123],[57,73,107,69,58],[64,44,78,56,63]]); ax.imshow(data,cmap='YlGnBu',aspect='auto',vmin=0,vmax=250); ax.set_xticks(range(5),['Bronx','Brooklyn','Manhattan','Queens','Staten Island']); ax.set_yticks(range(3),['Entire home','Private room','Shared room']);
for i in range(3):
 for j in range(5): ax.text(j,i,f'${data[i,j]}',ha='center',va='center',color='white' if data[i,j]>145 else '#172b39')
ax.set_title('Mean advertised nightly price (USD)',loc='left'); fig.tight_layout(); fig.savefig(out/'price_heatmap.png',dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.4)); names=['KNN','Linear','Decision tree','Random forest','Lasso','XGBoost']; x=np.arange(6); ax.bar(x-.18,[.18,.17,.4848,.79,.46,.55],.36,label='Train',color='#a5bdca'); ax.bar(x+.18,[.3447,.36,-.62,.39,.46,.57],.36,label='Test',color='#426b83'); ax.text(0+.18,.3447+.025,'0.3447',ha='center',fontsize=9); ax.text(2-.18,.4848+.025,'0.4848',ha='center',fontsize=9); ax.axhline(0,color='#444',lw=.8); ax.set_xticks(x,names,rotation=20,ha='right'); ax.set_ylabel('Reported R²'); ax.legend(frameon=False); ax.set_title('Historical model experiments — R²',loc='left'); fig.tight_layout(); fig.savefig(out/'model_comparison.png',dpi=160); plt.close(fig)
