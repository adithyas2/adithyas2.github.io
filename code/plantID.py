import numpy as np
from PIL import Image


# BioCLIP: a CLIP model (lecture 13 neural networks, but a big pretrained one)
# trained by the Imageomics Institute on TreeOfLife-10M, 10 million pictures
# of plants, animals and fungi labeled with their species. It does "zero-shot"
# classification: the picture and a text like "a photo of Peperomia
# obtusifolia" are both turned into vectors, and the label whose vector is
# closest to the picture wins. So it can pick from any list of names without
# being trained on that list.
MODEL_NAME = "BioCLIP (imageomics/bioclip, ViT-B/16, open_clip)"
MODEL_HUB = "hf-hub:imageomics/bioclip"


def load_model():
    import torch
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_HUB)
    tokenizer = open_clip.get_tokenizer(MODEL_HUB)
    model.eval()
    return model, preprocess, tokenizer


def identify_plant(image_paths, labels, crops=None, top_k=5):
    """
    Zero-shot plant identification.

    Parameters
    ----------
    image_paths : list of str
        A few daytime photos of the plant. The scores are averaged over them so
        one blurry photo does not decide it.
    labels : list of str
        Text for every candidate plant (here: every plant in the growth rate
        data set, so whatever the model picks can be looked up right away).
    crops : list of (x0, y0, x1, y1) or None
        Box around the plant in each photo, so the window and desk do not
        confuse the model.

    Returns
    -------
    list of (label_index, probability), best first
    """
    import torch

    model, preprocess, tokenizer = load_model()

    # text side, do it in chunks so it does not use too much memory
    text_feats = []
    with torch.no_grad():
        for i in range(0, len(labels), 128):
            tok = tokenizer(["a photo of " + l for l in labels[i:i + 128]])
            f = model.encode_text(tok)
            f = f / f.norm(dim=-1, keepdim=True)
            text_feats.append(f)
    text_feats = torch.cat(text_feats)

    probs_sum = np.zeros(len(labels))
    with torch.no_grad():
        for k, path in enumerate(image_paths):
            img = Image.open(path).convert("RGB")
            if crops is not None:
                img = img.crop(crops[k])
            x = preprocess(img).unsqueeze(0)
            f = model.encode_image(x)
            f = f / f.norm(dim=-1, keepdim=True)
            logits = 100.0 * f @ text_feats.T
            probs_sum += logits.softmax(dim=-1)[0].numpy()

    probs = probs_sum / len(image_paths)
    order = np.argsort(probs)[::-1][:top_k]
    return [(int(i), float(probs[i])) for i in order]
