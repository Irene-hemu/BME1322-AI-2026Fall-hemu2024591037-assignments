"""Manual Grad-CAM and residual attention rollout on matched 7x7 grids."""
import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from helpers.artifacts import RESULTS, read, update_result
from data import ROOT, DEFAULT_DATA, Derma, load_arrays
from infer import load_checkpoint, logits_for


def normalize(grid):
    grid = F.interpolate(grid[None,None], size=(28,28), mode='bilinear', align_corners=False)[0,0]
    span = grid.max()-grid.min()
    return (grid-grid.min())/span if span > 1e-12 else torch.zeros_like(grid)


def grad_cam(model, x, target):
    captured = {}
    def save_features(module, inputs, output):
        captured['features'] = output
        output.register_hook(lambda grad: captured.update(gradient=grad))
    handle = model.stage3.register_forward_hook(save_features)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        logits[0, target].backward()
        features = captured['features'].detach()[0]
        alpha = captured['gradient'].detach()[0].mean((1,2))
        raw = (alpha[:,None,None]*features).sum(0)
        # GAP-linear architecture yields an independent exact identity.
        expected = (model.head.weight[target,:,None,None]*features).sum(0)/49
        error = float((raw-expected.detach()).abs().max())
        return raw.relu().cpu(), dict(linear_identity_max_error=error,
                                      raw_range=float(raw.max()-raw.min()))
    finally:
        handle.remove()


@torch.no_grad()
def rollout_batch(model, x):
    _, layers = model(x, return_attention=True)
    joint = torch.eye(50, device=x.device)[None]
    for layer in layers:
        average = layer.mean(1) if layer.ndim == 4 else layer
        residual = .5*(average+torch.eye(50, device=x.device)[None])
        joint = residual @ joint
    return joint[:,0,1:].reshape(-1,7,7).cpu()


def rollout(model, x):
    if len(x) != 1:
        raise ValueError('Single-image attribution requires batch size 1')
    return rollout_batch(model, x)[0]


def plot_triplet(image, grid, title, path):
    heatmap = normalize(grid).numpy()
    fig, axes = plt.subplots(1,3,figsize=(8.5,2.8),layout='constrained')
    axes[0].imshow(image)
    shown = axes[1].imshow(heatmap,cmap='viridis',vmin=0,vmax=1)
    axes[2].imshow(image)
    axes[2].imshow(heatmap,cmap='viridis',vmin=0,vmax=1,alpha=.4)
    for ax, label in zip(axes, ('Original','Attribution','Overlay (alpha=0.4)')):
        ax.set_title(label)
        ax.axis('off')
    fig.colorbar(shown,ax=axes[1],fraction=.046,pad=.04)
    fig.suptitle(title,fontsize=10)
    fig.savefig(path,dpi=180)
    plt.close(fig)


def run(ckpt, out, data=DEFAULT_DATA):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, metadata = load_checkpoint(ckpt, device)
    if metadata['model'] not in ('cnn','vit'):
        raise ValueError('Spatial attribution is defined for CNN and ViT, not the flattened MLP.')
    arrays = load_arrays(data)
    logits = logits_for(model,metadata,arrays,'test',device)
    probs = logits.softmax(1).numpy()
    pred, confidence = probs.argmax(1), probs.max(1)
    labels = arrays['test_y']
    correct = np.flatnonzero(pred==labels)
    wrong = np.flatnonzero(pred!=labels)
    groups = [('correct_high', correct[np.argsort(-confidence[correct])][:2]),
              ('correct_low', correct[np.argsort(confidence[correct])][:2]),
              ('wrong', wrong[np.argsort(-confidence[wrong])][:2])]
    destination=Path(out)
    destination.mkdir(parents=True,exist_ok=True)
    dataset=Derma(arrays['test_x'],labels)
    key = 'no_position' if metadata.get('no_position') else metadata['model']
    grids = ROOT / 'runs' / 'attribution_grids' / key
    grids.mkdir(parents=True, exist_ok=True)
    records=[]
    for group, indices in groups:
        for index in indices:
            x=dataset[int(index)][0][None].to(device)
            checks={}
            if metadata['model']=='cnn':
                grid,checks=grad_cam(model,x,int(pred[index]))
            else:
                grid=rollout(model,x)
            path=destination/f'{metadata["model"]}_{group}_{index}.png'
            title=f'{metadata["model"].upper()} | test {index} | true={metadata["classes"][labels[index]]} | pred={metadata["classes"][pred[index]]} | p={confidence[index]:.3f}'
            plot_triplet(arrays['test_x'][index],grid,title,path)
            np.save(grids / (path.stem + '.npy'),grid.numpy())
            records.append(dict(index=int(index),group=group,true=int(labels[index]),pred=int(pred[index]),
                                confidence=float(confidence[index]),figure=path.name,
                                grid_min=float(grid.min()),grid_max=float(grid.max()),
                                grid_span=float(grid.max()-grid.min()),**checks))
    if metadata['model']=='cnn':
        zero,checks=grad_cam(model,torch.zeros(1,3,28,28,device=device),0)
        checks['zero_cam_range']=float(zero.max()-zero.min())
        # BN shifts a zero input into nonzero constants; zero padding of these
        # constants introduces edges. Remove the shifts as a causal control.
        control=copy.deepcopy(model)
        with torch.no_grad():
            for layer in control.modules():
                if isinstance(layer,torch.nn.BatchNorm2d):
                    layer.running_mean.zero_()
                    layer.bias.zero_()
        controlled,control_checks=grad_cam(control,torch.zeros(1,3,28,28,device=device),0)
        checks['zero_cam_range_without_bn_offsets']=float(controlled.max()-controlled.min())
        checks['control_identity_max_error']=control_checks['linear_identity_max_error']
        by_class=[]
        for target in range(7):
            native,native_check=grad_cam(model,torch.zeros(1,3,28,28,device=device),target)
            neutral,neutral_check=grad_cam(control,torch.zeros(1,3,28,28,device=device),target)
            by_class.append(dict(target=target,zero_cam_range=float(native.max()-native.min()),
                                 raw_range=native_check['raw_range'],
                                 controlled_range=float(neutral.max()-neutral.min()),
                                 identity_error=native_check['linear_identity_max_error']))
        checks['per_class']=by_class
        checks['max_zero_cam_range']=max(r['zero_cam_range'] for r in by_class)
        checks['max_controlled_range']=max(r['controlled_range'] for r in by_class)
        black=(-torch.tensor(metadata['mean'],device=device)/torch.tensor(metadata['std'],device=device)).view(1,3,1,1).expand(1,3,28,28).contiguous()
        replicate=copy.deepcopy(model)
        for layer in replicate.modules():
            if isinstance(layer,torch.nn.Conv2d):
                layer.padding_mode='replicate'
        black_checks=[]
        for target in range(7):
            native,native_check=grad_cam(model,black,target)
            replicated,replicate_check=grad_cam(replicate,black,target)
            black_checks.append(dict(target=target,black_rgb_cam_range=float(native.max()-native.min()),
                                     replicated_padding_cam_range=float(replicated.max()-replicated.min()),
                                     identity_error=native_check['linear_identity_max_error']))
        checks['raw_black_input']=black_checks
        checks['max_raw_black_cam_range']=max(r['black_rgb_cam_range'] for r in black_checks)
        checks['max_raw_black_replicated_padding_range']=max(r['replicated_padding_cam_range'] for r in black_checks)
        np.save(grids/'cnn_zero_input.npy',zero.numpy())
        np.save(grids/'cnn_zero_input_without_bn_offsets.npy',controlled.numpy())
        update_result('attribution', cnn=records, cnn_zero_input_check=checks)
    else:
        update_result('attribution', **{key: records})
    return records


def paired(cnn_checkpoint,vit_checkpoint,out):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cnn,cnn_meta=load_checkpoint(cnn_checkpoint,device)
    vit,vit_meta=load_checkpoint(vit_checkpoint,device)
    arrays=load_arrays(DEFAULT_DATA)
    dataset=Derma(arrays['test_x'],arrays['test_y'])
    destination=Path(out)
    records=read(RESULTS/'attribution.json')['cnn']
    comparison=[]
    for record in records:
        index=record['index']
        x=dataset[index][0][None].to(device)
        cam,_=grad_cam(cnn,x,record['pred'])
        attention=rollout(vit,x)
        with torch.no_grad():
            vit_probability=vit(x).softmax(1)[0]
        fig,axes=plt.subplots(1,5,figsize=(11,2.6),layout='constrained')
        axes[0].imshow(arrays['test_x'][index])
        for ax,grid,title in zip(axes[1:],[cam,attention,cam,attention],
                                 ['CNN overlay','ViT overlay','CNN 7x7','ViT 7x7']):
            if 'overlay' in title:
                ax.imshow(arrays['test_x'][index])
                ax.imshow(normalize(grid),cmap='viridis',vmin=0,vmax=1,alpha=.4)
            else:
                normalized=(grid-grid.min())/(grid.max()-grid.min()).clamp_min(1e-12)
                ax.imshow(normalized,cmap='viridis',vmin=0,vmax=1)
            ax.set_title(title,fontsize=10)
        for ax in axes:
            ax.axis('off')
        axes[0].set_title(f'Test {index}')
        fig.suptitle(f'True: {cnn_meta["classes"][record["true"]]} | CNN: {cnn_meta["classes"][record["pred"]]} | ViT: {vit_meta["classes"][int(vit_probability.argmax())]}',fontsize=10)
        filename=f'paired_{index}.png'
        fig.savefig(destination/filename,dpi=180)
        plt.close(fig)
        comparison.append(dict(index=index,cnn_pred=record['pred'],vit_pred=int(vit_probability.argmax()),
                               vit_confidence=float(vit_probability.max()),figure=filename))
    update_result('attribution', paired=comparison)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--ckpt',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    run(args.ckpt,args.out)
