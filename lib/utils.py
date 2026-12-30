"""Label codec, greedy CTC decoding and corpus-level CER / WER."""

try:
    import editdistance

    def _edit(a, b):
        return editdistance.eval(a, b)
except ImportError:  # slower pure-python fallback, same result
    def _edit(a, b):
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            cur = [i]
            for j, y in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
            prev = cur
        return prev[-1]


def build_alphabet(texts):
    """Case-sensitive alphabet taken from the TRAIN labels only.
    Space, digits, punctuation and upper-case letters are all kept."""
    return "".join(sorted(set("".join(texts))))


class LabelCodec:
    """Index 0 is the CTC blank. Characters are numbered 1..len(alphabet)."""

    BLANK = 0

    def __init__(self, alphabet):
        self.alphabet = alphabet
        self.c2i = {c: i + 1 for i, c in enumerate(alphabet)}
        self.i2c = {i: c for c, i in self.c2i.items()}
        self.num_classes = len(alphabet) + 1

    def encode_one(self, text):
        """Characters that are not in the alphabet are dropped (never mapped to the blank)."""
        return [self.c2i[c] for c in text if c in self.c2i]

    def decode_greedy(self, logits, in_lens):
        """logits: (T, B, C). in_lens: valid number of time steps for every sample.
        Standard CTC collapse: merge repeats, then remove blanks."""
        best = logits.argmax(2).transpose(0, 1).cpu().tolist()
        lens = in_lens.tolist() if hasattr(in_lens, "tolist") else list(in_lens)
        out = []
        for seq, n in zip(best, lens):
            chars, prev = [], self.BLANK
            for k in seq[:n]:
                if k != prev and k != self.BLANK:
                    chars.append(self.i2c[k])
                prev = k
            out.append("".join(chars))
        return out


def line_cer(pred, gt):
    return _edit(pred, gt) / max(len(gt), 1)


def corpus_cer(preds, gts):
    """Total character edits / total reference characters (case-sensitive)."""
    edits = sum(_edit(p, g) for p, g in zip(preds, gts))
    return edits / max(sum(len(g) for g in gts), 1)


def corpus_wer(preds, gts):
    """Total word edits / total reference words (case-sensitive)."""
    edits = sum(_edit(p.split(), g.split()) for p, g in zip(preds, gts))
    return edits / max(sum(len(g.split()) for g in gts), 1)
