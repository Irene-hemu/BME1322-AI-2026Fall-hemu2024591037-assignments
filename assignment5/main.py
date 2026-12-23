"""Single entry point for measured experiments and derived artifacts."""
import argparse
import hashlib
from data import DEFAULT_DATA, ROOT, RUNS


def main(stage):
    from artifacts import main_experiments, main_run, read, run_missing
    manifest = read(ROOT/'references/dataset_manifest.json')
    if hashlib.md5(DEFAULT_DATA.read_bytes()).hexdigest() != manifest['md5']:
        raise ValueError(f'Expected the official DermaMNIST archive, got {DEFAULT_DATA}')
    if stage in ('all', 'train'):
        run_missing(RUNS, main_experiments())
    if stage in ('all','ablations'):
        from ablations import run_all
        run_all()
    if stage in ('all', 'weighted', 'extensions'):
        from extensions import train_weighted
        train_weighted()
    if stage == 'infer':
        from infer import run
        for entry in main_experiments():
            run(main_run(entry['model_name'], entry['seed']) / 'best.pt')
    if stage in ('extensions', 'all', 'report'):
        from extensions import evaluate
        evaluate()
    if stage in ('documents', 'extensions'):
        from reporting import render_documents
        render_documents()
    if stage == 'evaluate':
        from reporting import evaluate_main
        evaluate_main()
    if stage in ('all','report'):
        from reporting import generate
        generate()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['all','train','infer','evaluate','ablations','report','documents','weighted','extensions'], default='all')
    main(parser.parse_args().stage)
