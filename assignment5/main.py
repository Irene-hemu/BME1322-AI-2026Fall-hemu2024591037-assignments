"""Single entry point for measured experiments and derived artifacts."""
import argparse
from pathlib import Path
from data import RUNS

ROOT = Path(__file__).resolve().parent


def main(stage):
    from artifacts import find_completed,next_attempt,expected_settings,main_run
    if stage in ('all', 'train'):
        from train import run
        for model in ('mlp','cnn','vit'):
            for seed in (0,1,2):
                experiment = RUNS/f'{model}_s{seed}'
                if find_completed(experiment,expected_settings(model,seed)) is None:
                    run(model, seed, next_attempt(experiment))
    if stage in ('all','ablations'):
        from ablations import run_all
        run_all()
    if stage == 'infer':
        from infer import run
        for model in ('mlp','cnn','vit'):
            for seed in (0,1,2):
                checkpoint = main_run(model,seed)/'best.pt'
                run(checkpoint)
    if stage == 'evaluate':
        from reporting import evaluate_main
        evaluate_main()
    if stage in ('all','report'):
        from reporting import generate
        generate()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['all','train','infer','evaluate','ablations','report'], default='all')
    main(parser.parse_args().stage)
