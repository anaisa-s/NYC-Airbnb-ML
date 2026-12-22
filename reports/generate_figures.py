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
# Saved outputs from Test-Final - Target eco.ipynb, in execution order.
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True,
                         gridspec_kw={'width_ratios':[5, 1.3]})
for ax, names, train, test, title in [
    (axes[0], ['KNN','Linear','Decision tree','Random forest','XGBoost'],
     [.1803,.1680,.4848,.7926,.549], [.3447,.3570,-.6160,.3895,.568], 'Nightly price in USD'),
    (axes[1], ['Lasso'], [.45519696], [.45973953], 'Log price')]:
    x = np.arange(len(names))
    for offset, values, label, color in [(-.19,train,'Train','#96b6c8'),(.19,test,'Test','#28546d')]:
        bars = ax.bar(x+offset, values, .37, label=label, color=color)
        ax.bar_label(bars, fmt='%.2f', fontsize=9, padding=3)
    ax.set_xticks(x, names, fontsize=10)
    ax.set_title(title, loc='left', fontsize=12)
    ax.axhline(0,color='#444',lw=.8)
    ax.set_ylim(-.8,1)
axes[0].set_ylabel('R²')
axes[0].legend(frameon=False, loc='lower left')
fig.tight_layout()
fig.savefig(out/'model_comparison.png',dpi=160)
