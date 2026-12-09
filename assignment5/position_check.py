"""Inference-only patch permutation check for the position-embedding ablation."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from data import DEFAULT_DATA, Derma, load_arrays
from explain import rollout
from infer import load_checkpoint


@torch.no_grad()
def check(full_checkpoint,no_position_checkpoint,out):
    torch.set_num_threads(8)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    full,full_meta=load_checkpoint(full_checkpoint,device)
    no_position,metadata=load_checkpoint(no_position_checkpoint,device)
    if metadata['model']!='vit' or not metadata['no_position']:
        raise ValueError('Expected a ViT trained with frozen zero position embeddings')
    if full_meta['model']!='vit' or full_meta.get('no_position',False):
        raise ValueError('Expected a standard ViT as the position-embedding control')
    assert torch.count_nonzero(no_position.pos_embed)==0
    arrays=load_arrays(DEFAULT_DATA)
    dataset=Derma(arrays['val_x'],arrays['val_y'])
    dataset.tf.transforms[-1].mean=metadata['mean']
    dataset.tf.transforms[-1].std=metadata['std']
    x=torch.stack([dataset[i][0] for i in range(32)]).to(device)
    permutation=torch.randperm(49,generator=torch.Generator().manual_seed(2026)).to(device)
    patches=F.unfold(x,kernel_size=4,stride=4)
    shuffled=F.fold(patches[:,:,permutation],output_size=(28,28),kernel_size=4,stride=4)
    base_logits=no_position(x)
    shuffled_logits=no_position(shuffled)
    logit_error=float((base_logits-shuffled_logits).abs().max())
    original_map=rollout(no_position,x[:1]).flatten()
    permuted_map=rollout(no_position,shuffled[:1]).flatten()
    restored=permuted_map[torch.argsort(permutation).cpu()]
    rollout_error=float((original_map-restored).abs().max())
    if logit_error>1e-5 or rollout_error>1e-6:
        raise AssertionError(f'Permutation equivariance failed: logits={logit_error}, rollout={rollout_error}')
    full_original,full_shuffled=full(x),full(shuffled)
    result=dict(split='val',indices=list(range(32)),patch_permutation=permutation.cpu().tolist(),
                no_position_logit_max_abs_diff=logit_error,
                no_position_rollout_unpermuted_max_abs_diff=rollout_error,
                no_position_argmax_unchanged=bool(torch.equal(base_logits.argmax(1),shuffled_logits.argmax(1))),
                full_position_logit_max_abs_diff=float((full_original-full_shuffled).abs().max()),
                full_position_probability_max_abs_diff=float((full_original.softmax(1)-full_shuffled.softmax(1)).abs().max()),
                full_position_argmax_changed_count=int((full_original.argmax(1)!=full_shuffled.argmax(1)).sum()))
    destination=Path(out)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,indent=2))
    return result
