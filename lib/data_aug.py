"""IAM augmentation of TrOCR, taken from microsoft/unilm, trocr/data_aug.py (build_data_aug).

ONE of seven options per image, all equally likely. The same object is used for the CRNN and TrOCR.
The only adaptation: our lines are grayscale, the repo works on RGB, so we convert to RGB, apply,
and convert back (without this the underline would silently do nothing).

As in the repo, the output size can differ from the input: rotation enlarges the canvas and downscale
returns a (384//3, 384//3) image. Each model then resizes to its own input size.
Note on names: on dark ink / light paper the repo's "Dilation" (MaxFilter) makes strokes thinner and
"Erosion" (MinFilter) makes them thicker. Both are in the set, so the recipe is unaffected."""
import random

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageFilter

_NEAREST = transforms.InterpolationMode.NEAREST


class Dilation(torch.nn.Module):

    def __init__(self, kernel=3):
        super().__init__()
        self.kernel=kernel

    def forward(self, img):
        return img.filter(ImageFilter.MaxFilter(self.kernel))

    def __repr__(self):
        return self.__class__.__name__ + '(kernel={})'.format(self.kernel)

class Erosion(torch.nn.Module):

    def __init__(self, kernel=3):
        super().__init__()
        self.kernel=kernel

    def forward(self, img):
        return img.filter(ImageFilter.MinFilter(self.kernel))

    def __repr__(self):
        return self.__class__.__name__ + '(kernel={})'.format(self.kernel)

class Underline(torch.nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, img):
        img_np = np.array(img.convert('L'))
        black_pixels = np.where(img_np < 50)
        try:
            y1 = max(black_pixels[0])
            x0 = min(black_pixels[1])
            x1 = max(black_pixels[1])
        except:
            return img
        img = img.copy()
        for x in range(x0, x1):
            for y in range(y1, y1-3, -1):
                try:
                    img.putpixel((x, y), (0, 0, 0))
                except:
                    continue
        return img

class KeepOriginal(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, img):
        return img    


class PaperAugment:
    NAMES = ["rotation", "gaussian_blur", "dilation", "erosion", "downscale", "underline", "original"]

    def __init__(self, size=(384, 384)):
        self.ops = dict(zip(self.NAMES, [
            transforms.RandomRotation(degrees=(-10, 10), expand=True, fill=255),
            transforms.GaussianBlur(3),
            Dilation(3),
            Erosion(3),
            transforms.Resize((size[0] // 3, size[1] // 3), interpolation=_NEAREST),
            Underline(),
            KeepOriginal(),
        ]))

    def apply(self, name, img):
        return self.ops[name](img.convert("RGB")).convert("L")

    def __call__(self, img):
        return self.apply(random.choice(self.NAMES), img)
