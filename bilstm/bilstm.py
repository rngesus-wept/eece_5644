"""Train and evaluate BiLSTM on SemEval-2018 Task 1 E-c."""

import argparse
from collections import Counter
import itertools
import os

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm  # cosmetic progress bar

from semeval_data import EMOTIONS, load_splits


GLOVE_DIM = 300  # just in case we need to reuse this code with a different
         # GloVE input
RNG = None  # global RNG to be seeded on startup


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
            f' {embeddings.shape[1]} (expected {GLOVE_DIM}; delete '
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
            if (index := index_for_token.get(token, None)) is not None:
                row.append(index)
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


def batches(feature_rows: list[list], labels: np.ndarray, batch_size: int,
                        shuffle: bool = True):
    # Probably should just use torch.utils.data.DataLoader?
    if shuffle:
        permutation = RNG.permutation(len(feature_rows))
        feature_rows = [feature_rows[i] for i in permutation]
        labels = labels[permutation]

    for batch in itertools.batched(zip(feature_rows, labels),
                                   batch_size):
        # `batch` is a `batch_size`-tuple of feature-label pairs; recover the
        # original segments by re-zipping
        feature_rowz, labelz = zip(*batch)
        feature_row_lengths = torch.tensor([len(row) for row in feature_rowz])
        max_length = max(feature_row_lengths)
        padded_feature_rowz = torch.zeros(len(feature_rowz), max_length,
                                          dtype=torch.long)
        for idx, row in enumerate(feature_rowz):
            padded_feature_rowz[idx, :len(row)] = torch.tensor(row)
        yield padded_feature_rowz, feature_row_lengths, torch.tensor(labelz, dtype=torch.float32)


class BiLSTM(nn.Module):
    def __init__(self, embeddings, config):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.from_numpy(embeddings),
                                                      freeze=True, padding_idx=0)

        self.lstm = nn.LSTM(GLOVE_DIM, config['hidden'],
                            batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(config['dropout'])
        self.linear = nn.Linear(config['hidden'] * 2, 11)

    def forward(self, batch_rows, lengths):
        embedded = self.embedding(batch_rows)  # [B, L] -> [B, L, 300]
        packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths, batch_first=True, enforce_sorted=False)
        # Packing means we can just use the final state instead of picking out
        # the correct intermediate state (from the first return value) based on
        # real input length
        _, (encoded, _) = self.lstm(packed)  # [B, L, 300] -> [2, B, H]
        encoded_bi = torch.cat([encoded[0], encoded[1]], dim=1)  # [2, B, H] -> [B, 2H]
        masked_bi = self.dropout(encoded_bi)
        out = self.linear(masked_bi)  # [B, 2H] -> [B, 11]
        return out


def main(config):
    global RNG
    RNG = np.random.default_rng(config['seed'])
    torch.manual_seed(config['seed'])

    index_for_token, embeddings = load_embeddings(config)

    splits = load_splits()  # keys: 'train', 'validation', 'test'
    describe(splits)

    training_texts, training_labels = splits['train']
    training_token_strings = to_token_ids(training_texts, index_for_token)

    validation_texts, validation_labels = splits['validation']
    validation_token_strings = to_token_ids(validation_texts, index_for_token)

    model = BiLSTM(embeddings, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])

    positive_counts = training_labels.sum(axis=0)
    positive_weight = torch.tensor(    # Assess bigger penalties for missing rarer classes
        (len(training_labels) - positive_counts) / positive_counts, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=positive_weight)

    best_jaccard = -1
    last_epoch_with_improvement = -1
    os.makedirs(config['out'], exist_ok=True)
    for epoch in tqdm(range(config['epochs'])):
        model.train()  # Who decided on this naming??
        for batch_features, batch_lengths, batch_labels in batches(
                training_texts, training_labels, config['batch-size']):
            optimizer.zero_grad()
            loss = loss_fn(model(batch_features, batch_lengths), batch_labels)

        changed = train()
        if changed:
            last_epoch_with_update = epoch
        else:
            if epoch - last_epoch_with_improvement >= config['patience']:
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
                        help='run directory; default composes from flag values')
    config = vars(parser.parse_args())
    if config['out'] is None:
        config['out'] = os.path.join('out', '_'.join([f'seed{config["seed"]}',
                                                      f'hidden{config["hidden"]}',
                                                      f'drop{round(100*config["dropout"])}',
                                                      f'lr{config["lr"]:.1e}']))
    main(config)
