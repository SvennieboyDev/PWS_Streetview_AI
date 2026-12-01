"""
Berekent vingerafdrukken (embeddings) voor een willekeurige fotomap, met de
optie om de dashcam-balk en de motorkap weg te snijden.

Waarom bijsnijden? Veel Mapillary-foto's komen van dashcams. Onderin staat dan
vaak een balk met snelheid, datum en GPS, en de motorkap is zichtbaar. Daaraan
kan een model de maker herkennen in plaats van de omgeving (maker-lekkage).
Daarom wordt standaard de bovenste 5% en onderste 20% van elke foto weggehaald.

Gebruik: geef de naam van een map in data/ op.
  python scripts/maak_vingerafdrukken.py testset
  python scripts/maak_vingerafdrukken.py trainset_v2
  python scripts/maak_vingerafdrukken.py europa
Dat leest data/<naam>/<naam>.csv en schrijft data/embeddings/<naam>_crop.npz
(bijgesneden). Zonder bijsnijden: --niet-bijsnijden (dan <naam>.npz).

Opties:
  --encoder streetclip|dinov3|dinov2   (standaard streetclip)
  --boven 0.05 --onder 0.20            hoeveel er bij het bijsnijden af gaat

Slaat tussendoor op; na een onderbreking gaat het verder waar het was.
"""

import argparse
import csv
import os
from pathlib import Path

# Altijd vanuit de projectmap werken (de map boven scripts/), waar je het script ook start
os.chdir(Path(__file__).resolve().parent.parent)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ENCODERS = {
    "streetclip": ("geolocal/StreetCLIP", "clip"),
    "dinov3": ("facebook/dinov3-vitl16-pretrain-lvd1689m", "dino"),
    "dinov2": ("facebook/dinov2-large", "dino"),
}


def laad_encoder(sleutel):
    naam, soort = ENCODERS[sleutel]
    if soort == "clip":
        from transformers import CLIPModel, CLIPProcessor
        return CLIPModel.from_pretrained(naam), CLIPProcessor.from_pretrained(naam), soort
    from transformers import AutoImageProcessor, AutoModel
    return AutoModel.from_pretrained(naam), AutoImageProcessor.from_pretrained(naam), soort


def als_tensor(uitvoer):
    if isinstance(uitvoer, torch.Tensor):
        return uitvoer
    pooled = getattr(uitvoer, "pooler_output", None)
    return pooled if isinstance(pooled, torch.Tensor) else uitvoer[0]


def main():
    ap = argparse.ArgumentParser(description="Vingerafdrukken berekenen")
    ap.add_argument("naam", help="map in data/, bijv. testset, trainset_v2 of europa")
    ap.add_argument("--encoder", choices=list(ENCODERS), default="streetclip")
    ap.add_argument("--niet-bijsnijden", action="store_true")
    ap.add_argument("--boven", type=float, default=0.05)
    ap.add_argument("--onder", type=float, default=0.20)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    args.bijsnijden = not args.niet_bijsnijden
    fotomap = Path("data") / args.naam
    args.csv = fotomap / f"{args.naam}.csv"
    staart = ("_crop" if args.bijsnijden else "") + ("" if args.encoder == "streetclip" else f"_{args.encoder}")
    uit = Path("data/embeddings") / f"{args.naam}{staart}.npz"
    if not args.csv.exists():
        raise SystemExit(f"{args.csv} niet gevonden.")
    uit.parent.mkdir(parents=True, exist_ok=True)
    rijen = [r for r in csv.DictReader(open(args.csv, encoding="utf-8"))
             if (fotomap / r["bestand"]).exists()]
    klaar = {}
    if uit.exists():
        with np.load(uit) as z:
            klaar = dict(zip(z["bestanden"].tolist(), np.array(z["vectoren"])))

    def opslaan():
        namen = list(klaar)
        tmp = uit.with_name(uit.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, bestanden=np.array(namen),
                     vectoren=np.stack([klaar[n] for n in namen]) if namen else np.zeros((0, 1), np.float32))
        os.replace(tmp, uit)

    te_doen = [r["bestand"] for r in rijen if r["bestand"] not in klaar]
    print(f"{len(rijen)} foto's, {len(klaar)} al klaar, {len(te_doen)} te doen "
          f"({'bijgesneden' if args.bijsnijden else 'niet bijgesneden'}, {args.encoder}).")
    if not te_doen:
        return
    apparaat = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor, soort = laad_encoder(args.encoder)
    model = model.to(apparaat).eval()

    for i in range(0, len(te_doen), args.batch):
        groep, beelden = [], []
        for b in te_doen[i:i + args.batch]:
            try:
                with Image.open(fotomap / b) as img:
                    img = img.convert("RGB")
                    if args.bijsnijden:
                        w, h = img.size
                        img = img.crop((0, int(h * args.boven), w, int(h * (1 - args.onder))))
                    beelden.append(img)
                groep.append(b)
            except OSError:
                print(f"  {b} is kapot, overgeslagen")
        if groep:
            x = processor(images=beelden, return_tensors="pt")["pixel_values"].to(apparaat)
            with torch.no_grad():
                v = (als_tensor(model.get_image_features(pixel_values=x)) if soort == "clip"
                     else model(pixel_values=x).pooler_output)
            for b, vec in zip(groep, F.normalize(v.float(), dim=1).cpu().numpy()):
                klaar[b] = vec.astype(np.float32)
        gedaan = min(i + args.batch, len(te_doen))
        if (i // args.batch) % 10 == 9 or gedaan == len(te_doen):
            opslaan()
            print(f"  {gedaan}/{len(te_doen)}", flush=True)
    print(f"Klaar: {uit}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nGestopt. Start opnieuw om verder te gaan.")
