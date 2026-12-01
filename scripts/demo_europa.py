"""
Demo: laat het Europa-landmodel zien.

  python scripts/demo_europa.py                 # 12 willekeurige testfoto's (nooit gezien tijdens het trainen)
  python scripts/demo_europa.py --aantal 6 --seed 3
  python scripts/demo_europa.py --foto mijnfoto.jpg andere.jpg   # eigen foto's
  python scripts/demo_europa.py --zinvol        # alleen foto's waar iets op te zien is

Per foto: het echte land (bij testfoto's) en de 3 landen die het model het
waarschijnlijkst vindt, met percentages. Rand groen = eerste gok goed,
oranje = juiste land in de top 3, rood = niet in de top 3. De foto's worden
getoond zoals het model ze ziet: zonder de bovenste 5% en onderste 20%.
De figuur wordt ook opgeslagen als demo_europa.png in de map van het model.
"""

import argparse
import csv
import random
from pathlib import Path

import os
os.chdir(Path(__file__).resolve().parent.parent)

import joblib
import numpy as np


def kies_model():
    for m in ("resultaten/europa_beste", "resultaten/europa_ronde3", "resultaten/europa_ronde2", "resultaten/europa"):
        if (Path(m) / "landmodel.joblib").exists():
            return Path(m)
    raise SystemExit("Geen landmodel gevonden. Draai eerst scripts/train_europa.py.")


def vingerafdruk(paden):
    """StreetCLIP-vingerafdruk van eigen foto's, bijgesneden zoals bij het trainen."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained("geolocal/StreetCLIP").eval()
    proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
    beelden = []
    for p in paden:
        with Image.open(p) as img:
            img = img.convert("RGB")
            w, h = img.size
            beelden.append(img.crop((0, int(h * 0.05), w, int(h * 0.80))))
    with torch.no_grad():
        v = model.get_image_features(pixel_values=proc(images=beelden, return_tensors="pt")["pixel_values"])
        v = getattr(v, "pooler_output", v)
        return torch.nn.functional.normalize(v.float(), dim=1).numpy()


GROEN, ORANJE, ROOD, GRIJS = "#1a7f37", "#c26a00", "#b42318", "#555555"


def bijgesneden(pad, verhouding=4 / 3):
    """Het deel van de foto dat het model ziet (zonder dashcam-balk/motorkap),
    daarna in het midden uitgesneden tot een vaste verhouding."""
    from PIL import Image
    with Image.open(pad) as img:
        img = img.convert("RGB")
    w, h = img.size
    img = img.crop((0, int(h * 0.05), w, int(h * 0.80)))
    w, h = img.size
    if w / h > verhouding:
        nw = int(h * verhouding); img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(w / verhouding); img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return img


def teken(resultaten, namen, uit, kolommen=4):
    """Raster van foto's; onder elke foto het echte land en de top 3."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    n = len(resultaten); k = min(kolommen, n); rijen = (n + k - 1) // k
    breed, hoog_foto, hoog_tekst = 3.4, 2.55, 1.05
    fig = plt.figure(figsize=(breed * k, (hoog_foto + hoog_tekst) * rijen), dpi=150)
    gs = fig.add_gridspec(2 * rijen, k, height_ratios=[hoog_foto, hoog_tekst] * rijen,
                          hspace=0.04, wspace=0.06, left=0.01, right=0.99, top=0.99, bottom=0.01)
    for i, (pad, echt, gok) in enumerate(resultaten):
        r, c = divmod(i, k)
        ax = fig.add_subplot(gs[2 * r, c])
        ax.imshow(bijgesneden(pad)); ax.set_xticks([]); ax.set_yticks([])
        codes = [g[0] for g in gok]
        rand = GRIJS if echt is None else GROEN if codes[0] == echt else ORANJE if echt in codes else ROOD
        for kant in ax.spines.values():
            kant.set_edgecolor(rand); kant.set_linewidth(4)
        tx = fig.add_subplot(gs[2 * r + 1, c]); tx.axis("off")
        y = 0.92
        if echt is not None:
            tx.text(0.0, y, f"Echt: {namen.get(echt, echt)}", fontsize=10, fontweight="bold",
                    va="top", transform=tx.transAxes)
            y -= 0.25
        for j, (code, pct) in enumerate(gok):
            goed = code == echt
            tx.text(0.0, y, f"{j + 1}. {namen.get(code, code)}  {pct:.0f}%", fontsize=9.5,
                    color=GROEN if goed else GRIJS, fontweight="bold" if goed else "normal",
                    va="top", transform=tx.transAxes)
            y -= 0.22
    fig.savefig(uit, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Demo van het Europa-landmodel")
    ap.add_argument("--aantal", type=int, default=12)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--foto", nargs="+", help="eigen foto('s) in plaats van testfoto's")
    ap.add_argument("--model", help="map met landmodel.joblib (standaard de nieuwste)")
    ap.add_argument("--zinvol", action="store_true", help="alleen zinvolle testfoto's (zie verbeter_europa.py)")
    args = ap.parse_args()
    map_ = Path(args.model) if args.model else kies_model()
    m = joblib.load(map_ / "landmodel.joblib")
    lr, namen = m["lr"], m["namen"]

    if args.foto:
        paden, echt = [Path(p) for p in args.foto], [None] * len(args.foto)
        X = vingerafdruk(paden)
    else:
        with np.load("data/embeddings/europa_crop.npz") as z:
            emb = dict(zip(z["bestanden"].tolist(), np.array(z["vectoren"])))
        test = [r for r in csv.DictReader(open("data/europa/europa.csv", encoding="utf-8"))
                if r["split"] == "test" and r["bestand"] in emb]
        if args.zinvol:
            if "t_zinvol" not in m:
                raise SystemExit("--zinvol werkt alleen met het model uit verbeter_europa.py")
            test = [r for r in test if (emb[r["bestand"]] @ m["t_zinvol"].T).max()
                    >= (emb[r["bestand"]] @ m["t_nietszeggend"].T).max()]
        test = random.Random(args.seed).sample(test, min(args.aantal, len(test)))
        paden = [Path("data/europa") / r["bestand"] for r in test]
        echt = [r["land"] for r in test]
        X = np.stack([emb[r["bestand"]] for r in test])

    P = lr.predict_proba((X - m["gem"]) / m["sd"])
    if m.get("alfa"):          # combinatie met StreetCLIP-tekst (zie train_europa.py)
        S = 100 * (X @ m["tekst"].T)
        L = np.log(P + 1e-9) + m["alfa"] * (S - S.max(1, keepdims=True))
        P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    goed1 = goed3 = n = 0
    resultaten = []
    for pad, e, p in zip(paden, echt, P):
        top = np.argsort(-p)[:3]
        gok = [(lr.classes_[i], 100 * p[i]) for i in top]
        regel = "  ".join(f"{k + 1}. {namen.get(c, c)} {pct:.0f}%" for k, (c, pct) in enumerate(gok))
        print(f"{pad.name:<28} " + (f"echt: {namen.get(e, e):<22}" if e else "") + regel)
        if e:
            n += 1; goed1 += gok[0][0] == e; goed3 += e in [c for c, _ in gok]
        resultaten.append((pad, e, gok))
    if n:
        print(f"\nEerste gok goed: {goed1}/{n}   juiste land in top 3: {goed3}/{n}")

    uit = map_ / "demo_europa.png"
    teken(resultaten, namen, uit)
    print(f"Figuur opgeslagen: {uit}")
    if hasattr(os, "startfile"):          # Windows: open de afbeelding in de fotoviewer
        os.startfile(uit.resolve())


if __name__ == "__main__":
    main()
