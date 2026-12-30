"""Run the course experiments or rebuild structured results from archived metrics."""
import argparse

import torch

from data import ROOT, RUNS, check_data
from helpers.artifacts import (main_experiments, main_run,
                               run_missing, run_record, update_result, write_result)

STAGES = ('all', 'train', 'infer', 'evaluate', 'ablations', 'extensions', 'res_cnn', 'summary')


def inference(evaluate=False):
    from infer import run
    from helpers.summary import export_main

    records, calibration, curves = {}, {}, []
    for entry in main_experiments():
        name = entry['name']
        directory = main_run(entry['model_name'], entry['seed'])
        checkpoint = directory / 'best.pt'
        output = ROOT / 'preds' / (name + '.csv')
        record = run_record(directory)
        record['inference'] = run(checkpoint, out=output, metrics_out=directory/'inference.metrics.json')
        print(name, record['inference']['device'], f"{record['inference']['images_per_second']:.1f} images/s")
        if evaluate:
            from helpers import verify, calibration as scaling
            from helpers.artifacts import history
            record['verification'] = verify.check(checkpoint, directory, output)
            calibration[name] = scaling.run(checkpoint)
            curves.extend(dict(run=name, **row) for row in history(directory))
        records[name] = record
    export_main(records, calibration, curves)
    return records, calibration


def grouped(rows):
    return {model: [rows[f'{model}_s{s}'] for s in range(3)] for model in ('mlp', 'cnn', 'vit')}


def evaluate_main():
    from helpers import plotting
    records, calibration = inference(evaluate=True)
    scores = grouped({k: v['metrics'] for k, v in records.items()})
    plotting.exploration()
    plotting.training_and_confusion(scores)
    plotting.calibration_figures(grouped(calibration))
    return scores


def evaluate_ablations(scores):
    import ablations
    import explain
    from helpers.plotting import data_curve

    entries = list(ablations.experiments())
    paths = {e['name']: ablations.ablation_run(e) for e in entries}
    runs = {k: run_record(path) for k, path in paths.items()}
    metrics = {k: v['metrics'] for k, v in runs.items()}
    data_curve(scores, metrics)
    f1, masks = ablations.compare_f1(scores, metrics)
    destination = ROOT / 'figures' / '08_attribution'
    cnn, vit = (main_run(m, 0)/'best.pt' for m in ('cnn', 'vit'))
    for checkpoint in (cnn, vit):
        explain.run(checkpoint, destination)
    explain.paired(cnn, vit, destination)
    no_position = paths['no_position_vit'] / 'best.pt'
    explain.run(no_position, ROOT / 'figures' / '09_no_position')
    position = ablations.check_position(vit, no_position)
    write_result('ablations', dict(runs=runs, f1_contrasts=f1, mask_contrasts=masks,
                                   position_equivariance=position))


def main(stage):
    if stage != 'summary':
        check_data()
    if stage in ('all', 'train'):
        run_missing(RUNS, main_experiments())
    if stage in ('all', 'ablations'):
        from ablations import run_all
        run_all()
    if stage in ('all', 'extensions'):
        from extra import extensions
        extensions.train_weighted()
        update_result('extensions', **extensions.evaluate())
    if stage == 'infer':
        inference()
    if stage in ('all', 'evaluate'):
        scores = evaluate_main()
        if stage == 'all':
            evaluate_ablations(scores)
    # The residual comparison uses the CPU protocol even when GPU records exist.
    if stage == 'res_cnn' or (stage == 'all' and not torch.cuda.is_available()):
        from extra.residual import run_three
        update_result('extensions', custom_res_cnn=run_three())
    if stage in ('all', 'summary'):
        from helpers.summary import export_summary
        export_summary()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=STAGES, default='all')
    main(parser.parse_args().stage)
