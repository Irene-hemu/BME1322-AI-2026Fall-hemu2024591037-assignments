"""Executable checks for numerical contracts; scoring remains evidence-based."""
import hashlib
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from data import DEFAULT_DATA, load_arrays
from infer import load_checkpoint, logits_for, run
from models import SmallCNN, SmallMLP, SmallViT
from explain import grad_cam, rollout


def check(ckpt, out, submitted=None):
    torch.set_num_threads(8)
    destination = Path(out)
    destination.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, metadata = load_checkpoint(ckpt, device)
    arrays = load_arrays(DEFAULT_DATA)
    first = logits_for(model, metadata, arrays, 'test', device, 256)
    second = logits_for(model, metadata, arrays, 'test', device, 31)
    probability_error = float((first.softmax(1)-second.softmax(1)).abs().max())
    assert probability_error < 1e-6, probability_error
    with TemporaryDirectory(dir=destination) as temp:
        first_csv = Path(submitted) if submitted else Path(temp)/'first.csv'
        if submitted is None:
            run(ckpt, out=first_csv)
        repeated = Path(temp)/'repeat.csv'
        run(ckpt, out=repeated)
        assert first_csv.read_bytes() == repeated.read_bytes(), 'Repeat inference changed CSV'
        digest = hashlib.md5(first_csv.read_bytes()).hexdigest()
        with first_csv.open() as stream:
            reader = csv.DictReader(stream)
            expected = ['index'] + ['prob_'+c for c in metadata['classes']] + ['pred','confidence']
            assert reader.fieldnames == expected, reader.fieldnames
            rows = list(reader)
    assert len(rows)==len(arrays['test_y'])
    written=np.array([[float(row['prob_'+c]) for c in metadata['classes']] for row in rows])
    assert np.array_equal(np.array([int(r['index']) for r in rows]),np.arange(len(rows)))
    assert np.max(abs(written.sum(1)-1))<1e-5
    assert np.min(written)>=0 and np.max(written)<=1
    assert np.array_equal(written.argmax(1),[int(r['pred']) for r in rows])
    assert np.max(abs(written.max(1)-[float(r['confidence']) for r in rows]))<1e-9
    with np.load(Path(ckpt).parent/'test_predictions.npz') as saved:
        train_probs = torch.from_numpy(saved['logits']).softmax(1)
        train_infer_probability_error = float((train_probs - first.softmax(1)).abs().max())
        np.testing.assert_array_equal(saved['labels'], arrays['test_y'])
    np.testing.assert_allclose(written, first.softmax(1).numpy(), rtol=0, atol=1e-9)
    assert train_infer_probability_error<1e-6,train_infer_probability_error
    result = dict(batch_probability_max_error=probability_error, csv_md5=digest,
                  csv_repeat_identical=True, checkpoint=str(ckpt), device=str(device),csv_contract=True,
                  training_inference_probability_max_error=train_infer_probability_error)
    if metadata['model'] == 'cnn':
        x = torch.randn(1,3,28,28,device=device)
        grid, checks = grad_cam(model,x,4)
        assert grid.shape == (7,7)
        assert checks['linear_identity_max_error'] < 1e-6
        result.update(checks)
    (destination/'verification.json').write_text(json.dumps(result,indent=2))
    return result


def model_checks():
    x = torch.randn(2,3,28,28)
    counts={}
    for name, model in [('mlp',SmallMLP()),('cnn',SmallCNN()),('vit',SmallViT())]:
        model.eval()
        assert model(x).shape == (2,7)
        counts[name]=sum(p.numel() for p in model.parameters())
    model=SmallViT().eval()
    logits,attention=model(x,return_attention=True)
    assert len(attention)==4 and all(a.shape==(2,4,50,50) for a in attention)
    assert all(torch.allclose(a.sum(-1),torch.ones_like(a.sum(-1)),atol=1e-6) for a in attention)
    assert rollout(model,x[:1]).shape==(7,7)
    return counts


def data_order_probe():
    """Check how the reference's global RNG couples initialization and sampling."""
    from torch.utils.data import DataLoader,TensorDataset
    from models import build_model,default_config
    first_indices={}
    for name in ('mlp','cnn','vit'):
        torch.manual_seed(0)
        loader=DataLoader(TensorDataset(torch.arange(7007)),batch_size=128,
                          shuffle=True,drop_last=True,num_workers=0)
        model=build_model(name,default_config(name))
        first_indices[name]=next(iter(loader))[0][:16].tolist()
    return dict(seed=0,first_16_training_indices=first_indices,
                same_order=len({tuple(v) for v in first_indices.values()})==1,
                explanation='Reference initializes model after creating loaders; model initialization consumes global torch RNG before the first sampler iterator.')


def recovery_check(source):
    import shutil
    from artifacts import find_completed,next_attempt,expected_settings
    workspace=Path(__file__).resolve().parent.parent
    temporary_root=workspace/'tmp'
    temporary_root.mkdir(exist_ok=True)
    assert temporary_root.resolve().is_relative_to(workspace.resolve())
    with TemporaryDirectory(prefix='assignment5_recovery_',dir=temporary_root) as name:
        base=Path(name).resolve()
        assert base.is_relative_to(temporary_root.resolve())
        for attempt in ('attempt_01','attempt_03'):
            (base/attempt).mkdir()
            for filename in ('best.pt','metrics.json','config.json','log.csv','test_predictions.npz'):
                shutil.copy2(Path(source)/filename,base/attempt/filename)
        (base/'attempt_02').mkdir()
        (base/'attempt_02'/'log.csv').write_text('incomplete')
        assert find_completed(base,expected_settings('mlp',0)).name=='attempt_03'
        (base/'attempt_03'/'test_predictions.npz').write_bytes(b'truncated')
        assert find_completed(base,expected_settings('mlp',0)).name=='attempt_01'
        assert next_attempt(base).name=='attempt_04'
        assert find_completed(base,expected_settings('mlp',0,epochs=2)) is None
        assert (base/'attempt_02'/'log.csv').read_text()=='incomplete'
    return dict(corrupt_predictions_rejected=True,latest_matching_complete_selected=True,incomplete_attempt_preserved=True,
                next_attempt_increments=True,different_configuration_rejected=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--ckpt')
    parser.add_argument('--out',default='tmp/assignment5_verification')
    args=parser.parse_args()
    print(model_checks())
    if args.ckpt:
        print(check(args.ckpt,args.out))
