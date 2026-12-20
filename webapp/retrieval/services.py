import sys
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from clip import CLIP

_model = None


def get_model():
    global _model
    if _model is None:
        _model = CLIP()
    return _model


_gallery_cache = None

def load_gallery():
    global _gallery_cache
    if _gallery_cache is not None:
        return _gallery_cache

    model = get_model()
    cases_path = ROOT / "demo_data" / "cases.json"
    with open(cases_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    gallery = data["gallery"]
    rows = []

    for case in gallery:
        image_rel = case["image"]                 # images/xxx.jpg
        image_path = ROOT / "demo_data" / image_rel

        text = case.get("text") or case.get("caption", "")
        caption = case.get("caption", "")
        headline = case.get("headline", "")

        img_feat = model.encode_image(str(image_path))[0]
        text_feat = model.encode_text(text)[0]

        rows.append({
            "article_id": case.get("article_id", ""),
            "image": image_rel,
            "caption": caption,
            "headline": headline,
            "text": text,
            "url": case.get("url", ""),
            "img_feature": img_feat,
            "text_feature": text_feat,
        })

    _gallery_cache = rows
    return _gallery_cache


def text_search(query, top_k=5):
    model = get_model()
    rows = load_gallery()

    q = model.encode_text(query)[0]
    img_feats = np.stack([r["img_feature"] for r in rows])
    scores = img_feats @ q

    order = np.argsort(-scores)[:top_k]
    results = []

    for i in order:
        r = rows[i]
        results.append({
            "score": float(scores[i]),
            "article_id": r["article_id"],
            "image": r["image"],
            "caption": r["caption"],
            "headline": r["headline"],
            "url": r["url"],
        })

    return results


def image_search(image_path, top_k=5):
    model = get_model()
    rows = load_gallery()

    q = model.encode_image(str(image_path))[0]
    text_feats = np.stack([r["text_feature"] for r in rows])
    scores = text_feats @ q

    order = np.argsort(-scores)[:top_k]
    results = []

    for i in order:
        r = rows[i]
        results.append({
            "score": float(scores[i]),
            "article_id": r["article_id"],
            "image": r["image"],
            "caption": r["caption"],
            "headline": r["headline"],
            "url": r["url"],
        })

    return results