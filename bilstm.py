"""Train and evaluate BiLSTM on SemEval-2018 Task 1 E-c."""

import argparse
from collections import Counter
import os

import numpy as np
import torch
import torch.nn as nn

from semeval_data import EMOTIONS, load_splits


GLOVE_DIM = 300  # just in case we need to reuse this code with a different
                 # GloVE input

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


def load_embeddings(config):
    """Load embeddings from cache or compute them from GloVe dump."""
    if os.path.exists(config['embed-cache']):
        cache = np.load(config['embed-cache'])
        vocab, embeddings = cache['vocab'], cache['embeddings']
        assert len(vocab) == embeddings.shape[0], (
            f'Cache {config["embed-cache"]} contains {len(vocab)} tokens with '
            f'{embeddings.shape[0]} embeddings; delete {config["embed-cache"]} '
            'to regenerate.')
        assert GLOVE_DIM == embeddings.shape[1], (
            f'Cache {config["embed-cache"]} contains vectors of unexpected size'
            f' {embedings.shape[1]} (expected {GLOVE_DIM}; delete '
            f'{config["embed-cache"]} to regenerate.')
        index_for_token = {token: idx for idx, token in enumerate(vocab)}
        return index_for_token, embeddings

    print(f'No embedding cache found at {config["embed-cache"]}')
    print(f'Rebuilding from {config["glove"]}...')
    vocab = ['<pad>', '<unk>']
    embeddings = np.zeros((2, GLOVE_DIM), dtype=np.float32)
    index_for_token = {token: idx for idx, token in enumerate(vocab)}

    rows = []
    with open(config['glove']) as f:
        for line in f:
            token, rest = line.split(' ', maxsplit=1)
            index_for_token[token] = len(vocab)
            vocab.append(token)
            rows.append(np.array(rest.split(), dtype=np.float32))
    print(f'  ... read {len(rows)} embeddings from {config["glove"]}')
    embeddings = np.concatenate([embeddings, np.stack(rows)])
    np.savez_compressed(config['embed-cache'],
                        embeddings=embeddings,
                        vocab=np.array(vocab))
    return index_for_token, embeddings


def tokenize(text):
    """Split an input text into pieces. This is just a split; no embedding math yet."""
    return text.lower().split()


def to_token_ids(texts: list, index_for_token: dict[str, int], unknown_id=1):
    result, tokens_total, tokens_missed, missed_tokens = [], 0, 0, Counter()
    for text in texts:
        tokens = tokenize(text)
        row = []
        for token in tokens:
            tokens_total += 1
            if token in index_for_token:
                row.append(index_for_token[token])
            else:
                row.append(unknown_id)
                tokens_missed += 1
                missed_tokens[token] += 1
        result.append(row)
    if tokens_missed:
        print(f'Embedding miss on {tokens_missed} out of {tokens_total} '
              f'tokens ({tokens_missed / tokens_total:.2%}).')
        print(f'Most common: ')
        for token, count in missed_tokens.most_common(20):
            print(f'    {count} times: {token}')
    return result


def main(config):
    splits = load_splits()  # keys: 'train', 'validation', 'test'
    describe(splits)
    training_texts, training_labels = splits['train']

    index_for_token, embeddings = load_embeddings(config)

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
                                                      f'drop{round(100*config["dropout"])}',
                                                      f'lr{config["lr"]:.1e}']))
    main(config)
