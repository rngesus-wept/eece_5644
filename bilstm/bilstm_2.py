"""Train and evaluate a two-layer BiLSTM on SemEval-2018 Task 1 E-c.

Clone of bilstm.py but with a second stacked LSTM layer.
"""
# Run this from the project root: python -m bilstm.bilstm_2

import argparse
from collections import Counter
import itertools
import json
import os
import re

import numpy as np
from sklearn.metrics import classification_report, precision_recall_fscore_support
import torch
import torch.nn as nn

from semeval_data import EMOTIONS, evaluate, load_splits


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
    if os.path.exists(config['embed_cache']):
        cache = np.load(config['embed_cache'])
        vocab, embeddings = cache['vocab'], cache['embeddings']
        assert len(vocab) == embeddings.shape[0], (
            f'Cache {config["embed_cache"]} contains {len(vocab)} tokens with '
            f'{embeddings.shape[0]} embeddings; delete {config["embed_cache"]} '
            'to regenerate.')
        index_for_token = {token: idx for idx, token in enumerate(vocab)}
        return index_for_token, embeddings

    print(f'No embedding cache found at {config["embed_cache"]}')
    print(f'Rebuilding from {config["glove"]}...')
    vocab = ['<pad>', '<unk>']
    index_for_token = {token: idx for idx, token in enumerate(vocab)}

    rows = []
    with open(config['glove']) as f:
        for line in f:
            token, rest = line.split(' ', maxsplit=1)
            index_for_token[token] = len(vocab)
            vocab.append(token)
            rows.append(np.array(rest.split(), dtype=np.float32))
    print(f'  ... read {len(rows)} embeddings from {config["glove"]}')
    width = len(rows[0])
    embeddings = np.concatenate([np.zeros((2, width), dtype=np.float32),
                                 np.stack(rows)])
    np.savez_compressed(config['embed_cache'],
                        embeddings=embeddings,
                        vocab=np.array(vocab))
    return index_for_token, embeddings


DIGIT_WORDS = {
    '0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
    '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine',
    '10': 'ten', '11': 'eleven', '12': 'twelve', '13': 'thirteen',
    '14': 'fourteen', '15': 'fifteen', '16': 'sixteen', '17': 'seventeen',
    '18': 'eighteen', '19': 'nineteen', '20': 'twenty', '25': 'twenty five',
    '30': 'thirty', '40': 'forty', '50': 'fifty', '60': 'sixty',
    '70': 'seventy', '80': 'eighty', '90': 'ninety', '100': 'hundred',
    '1000': 'thousand', '1st': 'first', '2nd': 'second', '3rd': 'third',
    '4th': 'fourth', '5th': 'fifth', '6th': 'sixth', '7th': 'seventh',
    '8th': 'eighth', '9th': 'ninth', '10th': 'tenth',
}
def tokenize(text, version=2):
    """Split an input text into pieces. This is just a split; no embedding math yet.

    The tokenizer changed by adding statements only, so each version replays a
    prefix of the current ones. Version 1 is the original (through y'all
    expansion and token extraction); version 2 adds the digit and ordinal map
    (years -> "year", cardinals and ordinals spelled out, leftover bare
    numerals dropped).
    """
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+", " ", text)
    text = re.sub(r"[#@]", " ", text)
    text = text.replace('\u2018', "'").replace('\u2019', "'")
    text = re.sub(r"n't\b", " n't", text)
    text = re.sub(r"'(m|re|ll|ve|d|s)\b", r" '\1", text)
    text = re.sub(r"\by'all('?s)?\b", "you all", text)
    if version >= 2:
        text = re.sub(r"\b(19|20)\d{2}\b", "year", text)
        text = re.sub(r"\b\d+(st|nd|rd|th)?\b",
                      lambda m: DIGIT_WORDS.get(m.group(), ""), text)
    tokens = re.findall(r"n't|'(?:m|re|ll|ve|d|s)\b|\w+(?:'\w+)*", text)
    if version >= 2:
        return [t for t in tokens if not t.isdigit()]
    return tokens


def to_token_ids(texts: list, index_for_token: dict[str, int], unknown_id=1,
                 tokenizer_version=2):
    result, tokens_total, tokens_missed, missed_tokens = [], 0, 0, Counter()
    for text in texts:
        tokens = tokenize(text, tokenizer_version)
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
    # if tokens_missed:
    #     print(f'Embedding miss on {tokens_missed} out of {tokens_total} '
    #           f'tokens ({tokens_missed / tokens_total:.2%}).')
    #     print(f'Most common: ')
    #     for token, count in missed_tokens.most_common(20):
    #         print(f'    {count} times: {token}')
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
        yield padded_feature_rowz, feature_row_lengths, torch.tensor(np.stack(labelz), dtype=torch.float32)


class BiLSTM(nn.Module):
    def __init__(self, embeddings, config):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.from_numpy(embeddings),
                                                      freeze=True, padding_idx=0)

        self.lstm = nn.LSTM(embeddings.shape[1], config['hidden'],
                            num_layers=2, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(config['dropout'])
        self.linear = nn.Linear(config['hidden'] * 2, 11)

    def forward(self, batch_rows, lengths):
        embedded = self.embedding(batch_rows)  # [B, L] -> [B, L, 300]
        packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths, batch_first=True, enforce_sorted=False)
        # Packing means we can just use the final state instead of picking out
        # the correct intermediate state (from the first return value) based on
        # real input length
        _, (encoded, _) = self.lstm(packed)  # [B, L, 300] -> [2*2, B, H]
        encoded_bi = torch.cat([encoded[-2], encoded[-1]], dim=1)  # [2*2, B, H] -> [B, 2H]
        masked_bi = self.dropout(encoded_bi)
        out = self.linear(masked_bi)  # [B, 2H] -> [B, 11]
        return out


def predict(model, token_ids, labels, config, loss_fn):
    model.eval()
    predicted, actual = [], []
    loss, num_batches = 0.0, 0
    with torch.no_grad():
        for batch_features, batch_lengths, batch_labels in batches(
                token_ids, labels, config['batch_size'], shuffle=False):
            predicted.append(model(batch_features, batch_lengths))
            actual.append(batch_labels)
            loss += loss_fn(predicted[-1], actual[-1]).item()
            num_batches += 1
    return torch.cat(predicted), torch.cat(actual), loss / num_batches


def sweep_threshold(predicted, actual, threshold_values):
    # Returns best threshold, scores at best threshold, scores at threshold 0.5
    scores = [evaluate(actual.numpy().astype(int),
                       (torch.sigmoid(predicted) > threshold).int().numpy())
              for threshold in threshold_values]
    best_index = int(np.argmax([score['jaccard'] for score in scores]))
    return threshold_values[best_index], scores[best_index], scores[threshold_values.index(0.5)]


def main(config):
    global RNG
    RNG = np.random.default_rng(config['seed'])
    torch.manual_seed(config['seed'])
    stats_path = os.path.join(config['out'], 'stats.jsonl')
    model_path = os.path.join(config['out'], 'model.pt')

    index_for_token, embeddings = load_embeddings(config)

    splits = load_splits()  # keys: 'train', 'validation', 'test'
    describe(splits)

    training_texts, training_labels = splits['train']
    training_token_ids = to_token_ids(training_texts, index_for_token, tokenizer_version=config["tokenizer_version"])

    validation_texts, validation_labels = splits['validation']
    validation_token_ids = to_token_ids(validation_texts, index_for_token, tokenizer_version=config["tokenizer_version"])

    model = BiLSTM(embeddings, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])

    if config['no_pos_weight']:
        positive_weight = None
    else:
        positive_counts = training_labels.sum(axis=0)
        positive_weight = torch.tensor(    # Assess bigger penalties for missing rarer classes
            (len(training_labels) - positive_counts) / positive_counts, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=positive_weight)

    best_tau, best_validation_metrics = 0, {'jaccard': -1}
    last_epoch_with_improvement = -1
    os.makedirs(config['out'], exist_ok=True)
    for epoch in range(config['epochs']):
        training_loss = 0.0
        model.train()
        for batch_features, batch_lengths, batch_labels in batches(
                training_token_ids, training_labels, config['batch_size']):
            optimizer.zero_grad()
            predicted_labels = model(batch_features, batch_lengths)
            loss = loss_fn(predicted_labels, batch_labels)
            training_loss += loss.item()
            loss.backward()
            optimizer.step()
        training_loss /= -(-len(training_texts) // config['batch_size'])

        validation_predicted, validation_actual, validation_loss = (
            predict(model, validation_token_ids, validation_labels, config, loss_fn))
        best_threshold, best_metrics, median_metrics = sweep_threshold(
            validation_predicted, validation_actual, [i / 20.0 for i in range(1, 20)])

        stats = { 'epoch': epoch,
                  'training_loss': training_loss,
                  'validation_loss': validation_loss,
                  'validation_jaccard_midpoint': median_metrics['jaccard'],
                  'validation_jaccard_best': best_metrics['jaccard'],
                  'validation_jaccard_best_threshold': best_threshold,
                  'validation_macro_f1': best_metrics['macro_f1'],
                  'validation_micro_f1': best_metrics['micro_f1'],
                 }
        with open(stats_path, 'a') as f:
            f.write(json.dumps(stats) + '\n')

        if best_validation_metrics['jaccard'] < best_metrics['jaccard']:
            best_validation_metrics = best_metrics
            best_tau = best_threshold
            last_epoch_with_improvement = epoch
            # Frozen GloVe table excluded: it is byte-identical to the
            # embedding cache and ~460-950 MB per checkpoint.
            torch.save({k: v for k, v in model.state_dict().items()
                        if not k.startswith('embedding.')}, model_path)
            np.save(os.path.join(config['out'], 'validation_logits.npy'),
                    validation_predicted.numpy())
        else:
            if epoch - last_epoch_with_improvement >= config['patience']:
                break
    print('done training!')

    test_texts, test_labels = splits['test']
    test_token_ids = to_token_ids(test_texts, index_for_token, tokenizer_version=config["tokenizer_version"])
    model.load_state_dict(torch.load(model_path), strict=False)
    test_predicted, test_actual, test_loss = (
        predict(model, test_token_ids, test_labels, config, loss_fn))
    test_probabilities = (torch.sigmoid(test_predicted) > best_tau).int().numpy()
    test_metrics = evaluate(test_actual.numpy().astype(int), test_probabilities)
    np.save(os.path.join(config['out'], 'test_pred.npy'), test_probabilities)
    with open(os.path.join(config['out'], 'final.json'), 'w') as f:
        json.dump({'config': config, 'best_epoch': last_epoch_with_improvement,
                   'best_val': best_validation_metrics, 'test': test_metrics,
                   'test_loss': test_loss},
                  f, indent=2)

    # ---- run summary ----
    records = [json.loads(line) for line in open(stats_path)]
    print(f"\n{'epoch':>5} {'train_loss':>10} {'val_loss':>9} "
          f"{'J@0.5':>7} {'J@best':>7} {'tau*':>5} {'macroF1':>7} {'microF1':>7}")
    for r in records:
        print(f"{r['epoch']:>5} {r['training_loss']:>10.4f} {r['validation_loss']:>9.4f} "
              f"{r['validation_jaccard_midpoint']:>7.4f} {r['validation_jaccard_best']:>7.4f} "
              f"{r['validation_jaccard_best_threshold']:>5.2f} "
              f"{r['validation_macro_f1']:>7.4f} {r['validation_micro_f1']:>7.4f}")

    best = records[last_epoch_with_improvement]
    print(f"\nbest epoch {best['epoch']}: val J={best['validation_jaccard_best']:.4f} "
          f"@ tau={best['validation_jaccard_best_threshold']:.2f}")
    print(f"TEST:  Jaccard={test_metrics['jaccard']:.4f}  "
          f"microF1={test_metrics['micro_f1']:.4f}  macroF1={test_metrics['macro_f1']:.4f}"
          f"   (test_loss={test_loss:.4f})")
    print("\nPer-emotion test performance (support = gold positives):")
    report_text = classification_report(test_actual.numpy().astype(int),
                                        test_probabilities,
                                        labels=range(len(EMOTIONS)), target_names=EMOTIONS,
                                        zero_division=0)
    print(report_text)

    # ---- durable artifacts: machine-readable breakdown, human-readable report ----
    precision, recall, f1, support = precision_recall_fscore_support(
        test_actual.numpy().astype(int), test_probabilities,
        labels=range(len(EMOTIONS)), zero_division=0)
    per_emotion_path = os.path.join(config['out'], 'per_emotion_test.json')
    with open(per_emotion_path, 'w') as f:
        json.dump({emotion: {'precision': float(pi), 'recall': float(ri),
                             'f1': float(fi), 'support': int(si)}
                   for emotion, pi, ri, fi, si
                   in zip(EMOTIONS, precision, recall, f1, support)}, f, indent=2)

    report_path = os.path.join(config['out'], 'test_report.txt')
    with open(report_path, 'w') as f:
        f.write(f"run: {config['out']}\n")
        f.write(f"best epoch {best['epoch']}: val J={best['validation_jaccard_best']:.4f}"
                f" @ tau={best['validation_jaccard_best_threshold']:.2f}\n")
        f.write(f"TEST:  Jaccard={test_metrics['jaccard']:.4f}  "
                f"microF1={test_metrics['micro_f1']:.4f}  "
                f"macroF1={test_metrics['macro_f1']:.4f}"
                f"   (test_loss={test_loss:.4f})\n")
        f.write("\nPer-emotion test performance (support = gold positives):\n")
        f.write(report_text)
    print(f'wrote {per_emotion_path} and {report_path}')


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
    parser.add_argument('--no-pos-weight', action='store_true',
                        help='ablation: plain BCE, no class-balanced positive weights')
    parser.add_argument('--tokenizer-version', type=int, default=2,
                        help='1 = original tokenizer; 2 = adds the digit/ordinal map')
    parser.add_argument('--glove', default=os.environ.get('GLOVE_PATH', 'glove.6B.300d.txt'),
                        help='path to the raw GloVe vectors file')
    parser.add_argument('--embed-cache', default='glove_embed.npz',
                        help='cached embedding matrix + vocab built from --glove')
    parser.add_argument('--out', default=None,
                        help='run directory; default composes from flag values')
    config = vars(parser.parse_args())
    if config['out'] is None:
        config['out'] = os.path.join('out', '_'.join(['bilstm2',
                                                      f'seed{config["seed"]}',
                                                      f'b{config["batch_size"]}',
                                                      f'hidden{config["hidden"]}',
                                                      f'drop{round(100*config["dropout"])}',
                                                      f'lr{config["lr"]:.1e}']))
    main(config)
