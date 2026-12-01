"""
StreetCLIP fijnafstellen (fine-tunen) op Nederlandse straatfoto's, in Google Colab.

Waarom Colab? Fine-tunen past de laatste lagen van StreetCLIP zelf aan. Dat kan
alleen met een GPU; op een laptop duurt het dagen.

Wat het doet:
  1. Neemt StreetCLIP en zet alles vast behalve de laatste --lagen lagen.
  2. Leert vakjes voorspellen (k-means op de trainingsfoto's, 4 vakgroottes,
     met 'zachte' labels: vakjes dichtbij de echte plek tellen half mee).
  3. Snijdt elke foto bij (boven 5%, onder 20%) tegen dashcam-balken/motorkap.
  4. Houdt 10% van de makers apart als validatie; het beste tijdstip wordt bewaard.
  5. Schrijft nieuwe vingerafdrukken (npz) voor train en test. Die gaan daarna
     gewoon in train_beste_model.py.

Stappen in Colab (Runtime > Change runtime type > GPU):
  1. Zip op je laptop de mappen data/trainset_v2/ en data/testset/ (met de csv's erin)
     tot data.zip (rechtsklik > Comprimeren tot ZIP-bestand) en zet die in Google Drive.
  2. In een Colab-cel:
        from google.colab import drive; drive.mount('/content/drive')
        !unzip -q /content/drive/MyDrive/data.zip -d /content/data
        !pip -q install transformers
     Upload finetune_colab.py (mapicoon links) en draai:
        !python finetune_colab.py --data /content/data --uit /content/drive/MyDrive/finetune
  3. Download uit Drive: finetune/train_ft.npz en finetune/test_ft.npz, zet ze in
     data/embeddings/ en draai op je laptop:
        python scripts/train_beste_model.py --train-csv data/trainset_v2/trainset_v2.csv --train-emb data/embeddings/train_ft.npz --test-emb data/embeddings/test_ft.npz --uit resultaten/finetune

Duur op een gratis T4-GPU: ongeveer 1 tot 2 uur voor 8000 foto's en 4 rondes.
"""

import argparse
import csv
import hashlib
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans

MODEL = "geolocal/StreetCLIP"
KORRELS = [25, 50, 100, 200]
TAU_KM = 50.0
GEMIDDELD = (0.48145466, 0.4578275, 0.40821073)     # CLIP-normalisatie
SPREIDING = (0.26862954, 0.26130258, 0.27577711)


def afstanden(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1)[:, None], np.radians(lat2)[None, :]
    dl = np.radians(lon2)[None, :] - np.radians(lon1)[:, None]
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def lees_csv(pad, map_):
    rijen = [r for r in csv.DictReader(open(pad, encoding="utf-8")) if (map_ / r["bestand"]).exists()]
    for r in rijen:
        r["pad"] = map_ / r["bestand"]
        r["lat"], r["lon"] = float(r["lat"]), float(r["lon"])
    return rijen


class Fotos(torch.utils.data.Dataset):
    def __init__(self, rijen, grootte, labels=None, leren=False, boven=0.05, onder=0.20):
        self.rijen, self.grootte, self.labels, self.leren = rijen, grootte, labels, leren
        self.boven, self.onder = boven, onder

    def __len__(self):
        return len(self.rijen)

    def __getitem__(self, i):
        with Image.open(self.rijen[i]["pad"]) as img:
            img = img.convert("RGB")
        w, h = img.size
        img = img.crop((0, int(h * self.boven), w, int(h * (1 - self.onder))))
        w, h = img.size
        if self.leren:                      # kleine willekeurige uitsnede
            s = random.uniform(0.8, 1.0)
            cw, ch = int(w * s), int(h * s)
            x0, y0 = random.randint(0, w - cw), random.randint(0, h - ch)
            img = img.crop((x0, y0, x0 + cw, y0 + ch)); w, h = img.size
        k = min(w, h)                       # vierkant uit het midden
        img = img.crop(((w - k) // 2, (h - k) // 2, (w - k) // 2 + k, (h - k) // 2 + k))
        img = img.resize((self.grootte, self.grootte), Image.BICUBIC)
        x = torch.tensor(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        x = (x - torch.tensor(GEMIDDELD)[:, None, None]) / torch.tensor(SPREIDING)[:, None, None]
        y = self.labels[i] if self.labels is not None else torch.zeros(0)
        return x, y


class GeoClip(torch.nn.Module):
    def __init__(self, clip, aantal_vakjes):
        super().__init__()
        self.visie, self.projectie = clip.vision_model, clip.visual_projection
        d = clip.visual_projection.out_features
        self.koppen = torch.nn.ModuleList([torch.nn.Linear(d, n) for n in aantal_vakjes])

    def vingerafdruk(self, x):
        return F.normalize(self.projectie(self.visie(pixel_values=x).pooler_output), dim=1)

    def forward(self, x):
        z = self.vingerafdruk(x)
        return z, [k(z * 10) for k in self.koppen]


def maak_vakjes(lat, lon):
    s = math.cos(math.radians(52.2))
    uit = []
    for n in KORRELS:
        n = min(n, len(lat))
        lab = KMeans(n_clusters=n, n_init=4, random_state=0).fit(np.stack([lat, lon * s], 1)).labels_
        mid = np.array([[lat[lab == c].mean(), lon[lab == c].mean()] for c in range(n)])
        uit.append(mid)
    return uit


def zachte_labels(lat, lon, middens):
    delen = []
    for mid in middens:
        d = afstanden(lat, lon, mid[:, 0], mid[:, 1])
        t = np.exp(-(d - d.min(1, keepdims=True)) / TAU_KM)
        delen.append(t / t.sum(1, keepdims=True))
    return torch.tensor(np.concatenate(delen, 1), dtype=torch.float32)


def voorspel_km(model, lader, middens, apparaat):
    """Voorspelt per foto het midden van het fijnste vakje (na optellen van alle grootten)."""
    model.eval(); uit, vingers = [], []
    fijn = middens[-1]
    # welk grof vakje hoort bij elk fijn vakje: dichtstbijzijnde midden
    koppeling = [afstanden(fijn[:, 0], fijn[:, 1], m[:, 0], m[:, 1]).argmin(1) for m in middens]
    with torch.no_grad(), torch.autocast(apparaat, enabled=apparaat == "cuda"):
        for x, _ in lader:
            z, logits = model(x.to(apparaat))
            score = sum(torch.log_softmax(l.float(), 1)[:, k] for l, k in zip(logits, koppeling))
            uit.append(fijn[score.argmax(1).cpu().numpy()])
            vingers.append(z.float().cpu().numpy())
    return np.concatenate(uit), np.concatenate(vingers)


def main():
    ap = argparse.ArgumentParser(description="StreetCLIP fine-tunen")
    ap.add_argument("--data", required=True, help="map met trainset_v2/ en testset/")
    ap.add_argument("--train", default="trainset_v2/trainset_v2.csv")
    ap.add_argument("--test", default="testset/testset.csv")
    ap.add_argument("--uit", required=True)
    ap.add_argument("--lagen", type=int, default=4, help="aantal laatste lagen dat mag veranderen")
    ap.add_argument("--rondes", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-fotos", type=int, default=0, help="alleen om te testen")
    args = ap.parse_args()

    random.seed(0); torch.manual_seed(0)
    data, uit = Path(args.data), Path(args.uit)
    uit.mkdir(parents=True, exist_ok=True)
    apparaat = "cuda" if torch.cuda.is_available() else "cpu"
    if apparaat == "cpu":
        print("LET OP: geen GPU gevonden. Kies in Colab: Runtime > Change runtime type > GPU.")

    train = lees_csv(data / args.train, (data / args.train).parent)
    test = lees_csv(data / args.test, (data / args.test).parent)
    if args.max_fotos:
        train, test = train[:args.max_fotos], test[:args.max_fotos // 4 or 1]
    testmakers = {r.get("maker", "") for r in test}
    voor = len(train)
    train = [r for r in train if r.get("maker", "") not in testmakers or not r.get("maker")]
    print(f"{voor - len(train)} trainingsfoto's van testmakers weggelaten.")
    # 10% van de makers als validatie
    val_maker = lambda m: int(hashlib.md5(m.encode()).hexdigest(), 16) % 10 == 0
    val = [r for r in train if val_maker(r.get("maker") or r["bestand"])]
    leer = [r for r in train if not val_maker(r.get("maker") or r["bestand"])]
    print(f"Leren: {len(leer)} | validatie: {len(val)} | test: {len(test)} foto's")

    lat, lon = np.array([r["lat"] for r in leer]), np.array([r["lon"] for r in leer])
    middens = maak_vakjes(lat, lon)

    from transformers import CLIPModel
    clip = CLIPModel.from_pretrained(MODEL)
    grootte = clip.config.vision_config.image_size
    model = GeoClip(clip, [len(m) for m in middens]).to(apparaat)
    del clip
    for p in model.parameters():
        p.requires_grad = False
    lagen = model.visie.encoder.layers
    leerbaar = list(lagen[-args.lagen:]) + [model.visie.post_layernorm, model.projectie]
    for m in leerbaar:
        for p in m.parameters():
            p.requires_grad = True
    for p in model.koppen.parameters():
        p.requires_grad = True

    def lader(rijen, leren, labels=None):
        return torch.utils.data.DataLoader(Fotos(rijen, grootte, labels, leren), batch_size=args.batch,
                                           shuffle=leren, num_workers=2, drop_last=leren and len(rijen) > args.batch)

    leer_lader = lader(leer, True, zachte_labels(lat, lon, middens))
    opt = torch.optim.AdamW([
        {"params": [p for m in leerbaar for p in m.parameters()], "lr": args.lr},
        {"params": model.koppen.parameters(), "lr": 1e-3}], weight_decay=1e-2)
    stappen = args.rondes * len(leer_lader)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, 1e-3], total_steps=max(stappen, 1),
                                               pct_start=0.1)
    schaal = torch.amp.GradScaler(enabled=apparaat == "cuda")
    grenzen = np.cumsum([0] + [len(m) for m in middens])

    def val_mediaan():
        p, _ = voorspel_km(model, lader(val, False), middens, apparaat)
        vl, vo = np.array([r["lat"] for r in val]), np.array([r["lon"] for r in val])
        return float(np.median(afstanden(vl, vo, p[:, 0], p[:, 1]).diagonal()))

    beste = val_mediaan() if val else float("inf")
    print(f"Voor het fine-tunen: validatie mediane fout {beste:.1f} km")
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, uit / "beste.pt")
    for ronde in range(args.rondes):
        model.train()
        for i, (x, y) in enumerate(leer_lader):
            x, y = x.to(apparaat), y.to(apparaat)
            with torch.autocast(apparaat, enabled=apparaat == "cuda"):
                _, logits = model(x)
            verlies = sum(-(y[:, a:b] * torch.log_softmax(l.float(), 1)).sum(1).mean()
                          for l, a, b in zip(logits, grenzen[:-1], grenzen[1:]))
            opt.zero_grad(); schaal.scale(verlies).backward(); schaal.step(opt); schaal.update(); plan.step()
            if i % 50 == 0:
                print(f"  ronde {ronde + 1} stap {i}/{len(leer_lader)} verlies {verlies.item():.3f}", flush=True)
        m = val_mediaan() if val else 0.0
        print(f"Ronde {ronde + 1}: validatie mediane fout {m:.1f} km", flush=True)
        if m < beste:
            beste = m
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, uit / "beste.pt")

    model.load_state_dict(torch.load(uit / "beste.pt"))
    p, v_test = voorspel_km(model, lader(test, False), middens, apparaat)
    tl, to = np.array([r["lat"] for r in test]), np.array([r["lon"] for r in test])
    f = afstanden(tl, to, p[:, 0], p[:, 1]).diagonal()
    print(f"\nTEST (alleen het vakjeshoofd): mediane fout {np.median(f):.1f} km, "
          f"binnen 25 km {100 * (f <= 25).mean():.1f}%")
    _, v_train = voorspel_km(model, lader(train, False), middens, apparaat)
    for naam, rijen, v in (("train_ft.npz", train, v_train), ("test_ft.npz", test, v_test)):
        np.savez(uit / naam, bestanden=np.array([r["bestand"] for r in rijen]), vectoren=v.astype(np.float32))
    print(f"Vingerafdrukken opgeslagen in {uit}/ (train_ft.npz, test_ft.npz)")


if __name__ == "__main__":
    main()
