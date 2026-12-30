"""Consistent publication-sized figures, derived only from saved results."""
import csv
from io import BytesIO

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from data import CLASSES, DEFAULT_DATA, ROOT, load_arrays
from helpers.artifacts import main_run

COLORS={'mlp':'#0072B2','cnn':'#D55E00','vit':'#009E73'}
TITLES = {'mlp': 'MLP', 'cnn': 'CNN', 'vit': 'ViT'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'savefig.dpi':180,'figure.dpi':110})


def save(fig,name):
    path=ROOT/'figures'/name
    path.parent.mkdir(parents=True,exist_ok=True)
    buffer = BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight')
    plt.close(fig)
    image = buffer.getvalue()
    if not path.exists() or path.read_bytes() != image:
        path.write_bytes(image)


def exploration():
    arrays=load_arrays(DEFAULT_DATA)
    fig,ax=plt.subplots(figsize=(7,3.3),layout='constrained')
    for offset,split,color in zip((-.25,0,.25),('train','val','test'),('#0072B2','#E69F00','#009E73')):
        counts=np.bincount(arrays[f'{split}_y'],minlength=7)
        ax.bar(np.arange(7)+offset,counts,.25,label=f'{split} (n={counts.sum()})',color=color)
    ax.set(xticks=range(7),xticklabels=CLASSES,ylabel='Images (log scale)',yscale='log')
    ax.legend()
    save(fig,'01_data_distribution.png')
    fig, axes = plt.subplots(3, 7, figsize=(10, 4.55), layout='constrained')
    for label, name in enumerate(CLASSES):
        axes[0, label].set_title(name)
        for row, index in enumerate(np.flatnonzero(arrays['train_y'] == label)[:3]):
            axes[row, label].imshow(arrays['train_x'][index])
            axes[row, label].set_axis_off()
    save(fig,'02_class_examples.png')


def training_and_confusion(records):
    fig,axes=plt.subplots(1,3,figsize=(11,3.1),layout='constrained')
    for ax,model in zip(axes,('mlp','cnn','vit')):
        for seed in (0,1,2):
            path=main_run(model,seed)/'log.csv'
            with path.open() as stream:
                rows=list(csv.DictReader(stream))
            ax.plot([int(r['epoch']) for r in rows],[float(r['val_macro_f1']) for r in rows],
                    label=f'seed {seed}',alpha=.85)
        ax.set(title=TITLES[model],xlabel='Epoch',ylabel='Validation macro-F1',ylim=(0, .75))
    axes[-1].legend()
    save(fig,'03_training_curves.png')
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    for ax,model in zip(axes,('mlp','cnn','vit')):
        matrix=np.mean([r['confusion'] for r in records[model]],axis=0)
        matrix=matrix/matrix.sum(1,keepdims=True)
        image=ax.imshow(matrix,cmap='cividis',vmin=0,vmax=1)
        for i in range(7):
            for j in range(7):
                ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=8,
                        color='white' if matrix[i,j]<.5 else 'black')
        ax.set(title=TITLES[model],xticks=range(7),yticks=range(7),xticklabels=CLASSES,
               yticklabels=CLASSES,xlabel='Predicted',ylabel='True')
        ax.tick_params(axis='x',rotation=45)
    fig.colorbar(image,ax=axes,shrink=.8,label='Recall fraction (three-seed mean)')
    save(fig,'04_confusion_matrices.png')


def calibration_figures(results):
    fig,axes=plt.subplots(1,3,figsize=(10,3.3),layout='constrained')
    for ax,model in zip(axes,('mlp','cnn','vit')):
        r=results[model][0]
        ax.plot([0,1],[0,1],'--',color='.6',linewidth=1)
        for key,label,style in [('raw_bins','Raw','o-'),('scaled_bins','Temperature-scaled','s-')]:
            bins=np.array(r[key]); nonempty=bins[:,0]>0
            ax.plot(bins[nonempty,1],bins[nonempty,2],style,label=label,markersize=4)
        ax.set(title=f'{TITLES[model]} (seed 0)',xlabel='Mean confidence',ylabel='Accuracy',xlim=(0,1),ylim=(0,1))
    axes[-1].legend(fontsize=8)
    save(fig,'05_reliability.png')
    fig,ax=plt.subplots(figsize=(6,3.8),layout='constrained')
    for model in ('mlp','cnn','vit'):
        curves=np.array([r['raw_selective']['risk'] for r in results[model]])
        coverage=results[model][0]['raw_selective']['coverage']
        mean,std=curves.mean(0),curves.std(0)
        ax.plot(coverage,mean,label=model.upper(),color=COLORS[model])
        ax.fill_between(coverage,np.maximum(0,mean-std),mean+std,color=COLORS[model],alpha=.15)
    ax.axhline(.1,color='.5',linestyle='--',linewidth=1)
    ax.set(xlabel='Coverage',ylabel='Error rate',xlim=(0,1),ylim=(0,.4))
    ax.legend()
    save(fig,'06_risk_coverage.png')


def data_curve(records,ablation):
    fig,ax=plt.subplots(figsize=(6,3.6),layout='constrained')
    for model in ('mlp','cnn','vit'):
        scores=[ablation[f'data_{model}_{f}']['macro_f1'] for f in (10,25,50)]+[records[model][0]['macro_f1']]
        ax.plot([10,25,50,100],scores,'o-',label=model.upper(),color=COLORS[model])
    ax.set(xlabel='Training data (%)',ylabel='Test macro-F1 (seed 0)',xticks=[10,25,50,100])
    ax.legend()
    save(fig,'07_data_curve.png')


def occlusion_effects(report):
    """Paired excess drop over each equal-area control, in probability points."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.65), sharey=True)
    fig.subplots_adjust(left=.15, right=.97, bottom=.23, top=.76, wspace=.12)
    fig.suptitle('Does masking the hottest cells lower confidence more?', y=.97,
                 fontsize=14, fontweight='bold')
    fig.text(.5, .855, f"{report['count']:,} validation images  ·  9 of 49 cells  ·  paired 95% bootstrap intervals",
             ha='center', color='#46515b')
    for ax, (name, title) in zip(axes, [('cnn', 'CNN · Grad-CAM'), ('vit', 'ViT · Rollout')]):
        ax.axvline(0, color='#667581', linewidth=1)
        for key, marker, color, offset in [('blur','o','#0072B2',.13), ('black','s','#D55E00',-.13)]:
            rows = [report['models'][name][key]['top_minus_'+c] for c in ('random','flipped','center')]
            means = np.array([r['mean'] for r in rows])*100
            lo, hi = np.array([r['ci95'] for r in rows]).T*100
            ax.errorbar(means, np.array([2,1,0])+offset, xerr=[means-lo, hi-means], fmt=marker,
                        color=color, markersize=6, capsize=3, linewidth=1.7, label=key.title())
        ax.set(yticks=[2,1,0], yticklabels=['Random','Flipped','Center'], ylim=(-.5,2.5), title=title)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', alpha=.14)
    limit = max(abs(v) for ax in axes for v in ax.get_xlim())
    for ax in axes:
        ax.set_xlim(-limit, limit)
    fig.text(.15, .055, 'Extra drop vs. control (percentage points)', fontsize=10)
    axes[1].legend(loc='lower center', bbox_to_anchor=(.5,-.41), ncol=2, frameon=False)
    save(fig, '10_occlusion.png')
