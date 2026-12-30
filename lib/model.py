import torch
import torch.nn as nn


def crnn_out_len(width):
    """Number of CTC time steps this CRNN (imgH = 32) produces for an input of the given width.
    (The notebooks verify this against a real forward pass.)"""
    return width // 4 + 1


class BidirectionalLSTM(nn.Module):
    def __init__(self, nIn, nHidden, nOut):
        super().__init__()
        self.rnn = nn.LSTM(nIn, nHidden, bidirectional=True)
        self.embedding = nn.Linear(nHidden * 2, nOut)

    def forward(self, input):
        recurrent, _ = self.rnn(input)
        T, b, h = recurrent.size()
        t_rec = recurrent.reshape(T * b, h)
        output = self.embedding(t_rec)
        return output.reshape(T, b, -1)


class CRNN(nn.Module):
    """CRNN of Shi et al. (conv layers -> 2-layer BiLSTM -> per-frame class scores).
    Input (B, nc, 32, W)  ->  output (T, B, nclass) with T = W // 4 + 1 (raw scores, no softmax)."""

    def __init__(self, imgH, nc, nclass, nh, n_rnn=2, leakyRelu=False):
        super().__init__()
        assert imgH == 32, "this layer layout collapses the height to 1 only for imgH = 32"
        ks = [3, 3, 3, 3, 3, 3, 2]
        ps = [1, 1, 1, 1, 1, 1, 0]
        ss = [1, 1, 1, 1, 1, 1, 1]
        nm = [64, 128, 256, 256, 512, 512, 512]
        cnn = nn.Sequential()

        def convRelu(i, batchNormalization=False):
            nIn = nc if i == 0 else nm[i - 1]
            nOut = nm[i]
            cnn.add_module('conv{0}'.format(i), nn.Conv2d(nIn, nOut, ks[i], ss[i], ps[i]))
            if batchNormalization:
                cnn.add_module('batchnorm{0}'.format(i), nn.BatchNorm2d(nOut))
            if leakyRelu:
                cnn.add_module('relu{0}'.format(i), nn.LeakyReLU(0.2, inplace=True))
            else:
                cnn.add_module('relu{0}'.format(i), nn.ReLU(True))

        convRelu(0)
        cnn.add_module('pooling0', nn.MaxPool2d(2, 2))
        convRelu(1)
        cnn.add_module('pooling1', nn.MaxPool2d(2, 2))
        convRelu(2, True)
        convRelu(3)
        cnn.add_module('pooling2', nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
        convRelu(4, True)
        convRelu(5)
        cnn.add_module('pooling3', nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
        convRelu(6, True)
        self.cnn = cnn
        self.rnn = nn.Sequential(BidirectionalLSTM(512, nh, nh), BidirectionalLSTM(nh, nh, nclass))

    def forward(self, input):
        conv = self.cnn(input)
        b, c, h, w = conv.size()
        assert h == 1, "the height of the conv output must be 1"
        conv = conv.squeeze(2).permute(2, 0, 1)       # (T, B, C)
        return self.rnn(conv)


# Alphabet of the pretrained model in crnn.pytorch (blank = index 0, characters 1..36)
PRETRAINED_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"


def load_crnn_pretrained(model, ckpt_path, alphabet=None, copy_matching_classes=True):
    """Initialises `model` from a crnn.pytorch checkpoint (what the TrOCR paper does for its CRNN baseline).
    - every tensor whose name and shape match is copied (all conv layers, the LSTMs, the first embedding);
    - the last classifier layer has a different number of classes and is skipped, except that, when
      copy_matching_classes is True and `alphabet` is given, its rows for the characters both alphabets
      share (0-9, a-z) and for the blank are copied into the new classifier.
    Returns (names loaded, names skipped)."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    own = model.state_dict()
    loaded, skipped = [], []
    for k, v in sd.items():
        if k in own and own[k].shape == v.shape:
            own[k] = v
            loaded.append(k)
        else:
            skipped.append(k)
    wk, bk = "rnn.1.embedding.weight", "rnn.1.embedding.bias"
    if copy_matching_classes and alphabet is not None and wk in skipped:
        assert sd[wk].shape[0] == len(PRETRAINED_ALPHABET) + 1, "unexpected pretrained alphabet size"
        own[wk][0], own[bk][0] = sd[wk][0], sd[bk][0]                        # blank
        for j, ch in enumerate(PRETRAINED_ALPHABET):
            if ch in alphabet:
                new = alphabet.index(ch) + 1
                own[wk][new], own[bk][new] = sd[wk][j + 1], sd[bk][j + 1]
    model.load_state_dict(own)
    return loaded, skipped
