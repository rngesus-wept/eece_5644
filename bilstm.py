"""Train and evaluate BiLSTM on SemEval-2018 Task 1 E-c."""

import argparse
import os

import torch
import torch.nn as nn

from semeval_data import EMOTIONS, load_splits


def describe(splits):
    print(f"{'split':<11}{'rows':>6}{'neutral':>9}{'avg labels':>12}")
    for name, (texts, Y) in splits.items():
        neutral = int((Y.sum(axis=1) == 0).sum())
        print(f"{name:<11}{len(texts):>6}{neutral:>9}{Y.sum(axis=1).mean():>12.2f}")
    total = sum(len(t) for t, _ in splits.values())
    print(f"{'total':<11}{total:>6}\n")

    _, Y_train = splits["train"]
    print("Train tweets per emotion:")
    for emo, count in sorted(zip(EMOTIONS, Y_train.sum(axis=0)), key=lambda x: -x[1]):
        print(f"  {emo:<13}{count:>5}  ({count / len(Y_train):.1%})")
    print()


def build_embeddings(texts, cache=None):
    """Pull embeddings for the input texts from cache, or create and cache them."""
    # Pull as many embeddings as possible from the cache, if it exists

    # For any texts without an embedding, compute one and append it to the cache



def main(config):
    splits = load_splits()  # keys: 'train', 'validation', 'test'
    describe(splits)
    training_texts, training_labels = splits['train']

    embeddings = build_embeddings(training_texts, cache=config['embed-cache'])

    last_epoch_with_update = -1
    for epoch in range(config['epochs']):
        changed = train()
        if changed:
            last_epoch_with_update = epoch
        else:
            if epoch - last_epoch_with_update >= config['patience']:
                break
    print('done training!')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seed', type=int, default=31415)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--hidden', type=int, default=128,
                        help='BiLSTM hidden size per direction')
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=5,
                        help='stop after this many epochs with no validation gain')
    parser.add_argument('--glove', default=os.environ.get('GLOVE_PATH', 'glove.6B.300d.txt'),
                        help='path to the raw GloVe vectors file')
    parser.add_argument('--embed-cache', default='glove_embed.npz',
                        help='cached embedding matrix + vocab built from --glove')
    parser.add_argument('--out', default=None,
                        help='run directory; defaults to out/bilstm_seed<seed>')
    config = vars(parser.parse_args())
    if config['out'] is None:
        config['out'] = os.path.join('out', '_'.join(['bilstm',
                                                      f'seed{config["seed"]}',
                                                      f'hidden{config["hidden"]}',
                                                      f'drop{100*int(config["dropout"])}',
                                                      f'lr{config["lr"]:.1e}']))
    main(config)
