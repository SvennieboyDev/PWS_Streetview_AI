"""
StreetCLIP zelf bijtrainen (fine-tunen) om het land te herkennen. Vereist een
NVIDIA-videokaart (PyTorch met CUDA).

  python scripts/finetune_europa.py --tot 06:45

Hoe het werkt:
  - De eerste lagen van StreetCLIP blijven vast; alleen de laatste --lagen lagen
    (standaard 6) en een 'kop' die het land kiest worden bijgetraind.
  - De kop begint met de StreetCLIP-landnamen ("A Street View photo in France."),
    dus het model start op het niveau van StreetCLIP zonder training.
  - Foto's worden bijgesneden zoals overal (boven 5%, onder 20% weg).
  - Validatie: 10% van de makers uit de trainingsset. De testfoto's (kolom
    split = test) worden NIET gebruikt; na elke ronde wordt de beste versie
    op validatie bewaard.
  - Trainen gaat door tot vlak voor --tot (of --rondes, wat eerst komt).
  - Daarna: nieuwe vingerafdrukken voor alle Europa-foto's in
    data/embeddings/europa_ft.npz. Die gebruikt verbeter_europa.py.
"""

import argparse
import csv
import hashlib
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

import os
os.chdir(Path(__file__).resolve().parent.parent)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MODEL = "geolocal/StreetCLIP"
GEMIDDELD = (0.48145466, 0.4578275, 0.40821073)
SPREIDING = (0.26862954, 0.26130258, 0.27577711)


def log(t):
    print(f"[{datetime.now():%H:%M:%S}] {t}", flush=True)


def eindtijd(tekst):
    u, m = map(int, tekst.split(":"))
    e = datetime.now().replace(hour=u, minute=m, second=0, microsecond=0)
    return (e if e > datetime.now() else e + timedelta(days=1)).timestamp()


class Fotos(torch.utils.data.Dataset):
    def __init__(self, paden, labels, grootte, leren):
        self.paden, self.labels, self.grootte, self.leren = paden, labels, grootte, leren

    def __len__(self):
        return len(self.paden)

    def __getitem__(self, i):
        try:
            with Image.open(self.paden[i]) as img:
                img = img.convert("RGB")
        except OSError:
            img = Image.new("RGB", (self.grootte, self.grootte))
        w, h = img.size
        img = img.crop((0, int(h * 0.05), w, int(h * 0.80)))
        w, h = img.size
        if self.leren:                               # kleine willekeurige uitsnede + kleurvariatie
            s = random.uniform(0.75, 1.0)
            cw, ch = int(w * s), int(h * s)
            x0, y0 = random.randint(0, w - cw), random.randint(0, h - ch)
            img = img.crop((x0, y0, x0 + cw, y0 + ch)); w, h = img.size
        k = min(w, h)
        img = img.crop(((w - k) // 2, (h - k) // 2, (w - k) // 2 + k, (h - k) // 2 + k))
        img = img.resize((self.grootte, self.grootte), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        if self.leren:
            x = (x * random.uniform(0.85, 1.15) + random.uniform(-0.05, 0.05)).clamp(0, 1)
        x = (x - torch.tensor(GEMIDDELD)[:, None, None]) / torch.tensor(SPREIDING)[:, None, None]
        return x, self.labels[i]


class LandClip(torch.nn.Module):
    def __init__(self, clip, tekst):
        super().__init__()
        self.visie, self.projectie = clip.vision_model, clip.visual_projection
        self.kop = torch.nn.Linear(tekst.shape[1], tekst.shape[0])
        with torch.no_grad():                        # start = StreetCLIP zonder training
            self.kop.weight.copy_(tekst * 100.0)
            self.kop.bias.zero_()

    def vingerafdruk(self, x):
        return F.normalize(self.projectie(self.visie(pixel_values=x).pooler_output), dim=1)

    def forward(self, x):
        return self.kop(self.vingerafdruk(x))


def main():
    ap = argparse.ArgumentParser(description="StreetCLIP fine-tunen op Europese landen")
    ap.add_argument("--tot", default="06:45", help="uiterlijk klaar met trainen")
    ap.add_argument("--rondes", type=int, default=30)
    ap.add_argument("--lagen", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--csv", default="data/europa/europa.csv")
    ap.add_argument("--uit", default="data/embeddings/europa_ft.npz")
    ap.add_argument("--max-fotos", type=int, default=0, help="alleen om te testen")
    args = ap.parse_args()
    eind = eindtijd(args.tot)
    random.seed(0); torch.manual_seed(0)
    apparaat = "cuda" if torch.cuda.is_available() else "cpu"
    if apparaat == "cpu":
        log("LET OP: geen videokaart gevonden, dit wordt erg traag.")
    else:
        log(f"Videokaart: {torch.cuda.get_device_name(0)}")

    rijen = [r for r in csv.DictReader(open(args.csv, encoding="utf-8"))
             if (Path(args.csv).parent / r["bestand"]).exists()]
    if args.max_fotos:
        rijen = rijen[:args.max_fotos]
    map_ = Path(args.csv).parent
    train = [r for r in rijen if r["split"] == "train"]
    is_val = lambda m: int(hashlib.md5(("val" + m).encode()).hexdigest(), 16) % 10 == 0
    leer = [r for r in train if not is_val(r["maker"])]
    val = [r for r in train if is_val(r["maker"])]
    klassen = sorted({r["land"] for r in train})
    log(f"Leren {len(leer)}, validatie {len(val)} (andere makers), test niet gebruikt; {len(klassen)} landen")

    from transformers import CLIPModel, CLIPProcessor
    import train_europa as te
    landen = te.lees_landen("data/kaarten/europa_landen.geojson")
    clip = CLIPModel.from_pretrained(MODEL)
    proc = CLIPProcessor.from_pretrained(MODEL)
    with torch.no_grad():
        t = clip.get_text_features(**proc(text=[f"A Street View photo in {landen[c]['engels']}." for c in klassen],
                                          return_tensors="pt", padding=True))
        t = F.normalize(getattr(t, "pooler_output", t).float(), dim=1)
    grootte = clip.config.vision_config.image_size
    model = LandClip(clip, t)
    del clip
    for p in model.parameters():
        p.requires_grad = False
    leerbaar = list(model.visie.encoder.layers[-args.lagen:]) + [model.visie.post_layernorm, model.projectie]
    for m in leerbaar:
        for p in m.parameters():
            p.requires_grad = True
    for p in model.kop.parameters():
        p.requires_grad = True
    model.to(apparaat)

    lab = lambda rs: [klassen.index(r["land"]) for r in rs]
    paden = lambda rs: [map_ / r["bestand"] for r in rs]
    werkers = 4 if apparaat == "cuda" else 0

    def lader(rs, leren, batch):
        return torch.utils.data.DataLoader(Fotos(paden(rs), lab(rs), grootte, leren), batch_size=batch,
                                           shuffle=leren, num_workers=werkers, drop_last=leren,
                                           pin_memory=apparaat == "cuda")

    def evalueer(rs, batch):
        model.eval(); goed = n = 0
        with torch.no_grad(), torch.autocast("cuda", enabled=apparaat == "cuda"):
            for x, y in lader(rs, False, batch * 2):
                p = model(x.to(apparaat)).argmax(1).cpu()
                goed += (p == y).sum().item(); n += len(y)
        return goed / max(n, 1)

    batch = args.batch
    beste = evalueer(val, batch) if val else 0.0
    log(f"Start (= StreetCLIP zonder training): validatie {100 * beste:.1f}%")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, "data/embeddings/_ft_beste.pt")
    opt = torch.optim.AdamW([
        {"params": [p for m in leerbaar for p in m.parameters()], "lr": args.lr},
        {"params": model.kop.parameters(), "lr": args.lr * 10}], weight_decay=0.05)
    schaal = torch.amp.GradScaler(enabled=apparaat == "cuda")
    ronde_duur = None
    for ronde in range(args.rondes):
        # Stop als er geen tijd meer is voor nog een ronde + vingerafdrukken maken
        if ronde_duur and time.time() + ronde_duur * 1.8 > eind:
            log("Tijd bijna op, stoppen met trainen."); break
        start = time.time(); model.train()
        for g in opt.param_groups:             # leerkoers zakt langzaam
            g["lr"] = g.get("start_lr", g.setdefault("start_lr", g["lr"])) * 0.85 ** ronde
        try:
            for i, (x, y) in enumerate(lader(leer, True, batch)):
                with torch.autocast("cuda", enabled=apparaat == "cuda"):
                    verlies = F.cross_entropy(model(x.to(apparaat)).float(), y.to(apparaat), label_smoothing=0.1)
                opt.zero_grad(); schaal.scale(verlies).backward(); schaal.step(opt); schaal.update()
                if i % 50 == 0:
                    log(f"  ronde {ronde + 1} stap {i} verlies {verlies.item():.3f}")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); batch = max(4, batch // 2)
            log(f"Geheugen vol, batch verkleind naar {batch}; ronde opnieuw."); continue
        acc = evalueer(val, batch) if val else 0.0
        ronde_duur = time.time() - start
        log(f"Ronde {ronde + 1}: validatie {100 * acc:.1f}% ({ronde_duur / 60:.1f} min)")
        if acc > beste:
            beste = acc
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, "data/embeddings/_ft_beste.pt")

    model.load_state_dict(torch.load("data/embeddings/_ft_beste.pt"))
    log(f"Beste validatie {100 * beste:.1f}%. Vingerafdrukken maken voor alle {len(rijen)} foto's...")
    model.eval(); vingers = []
    with torch.no_grad(), torch.autocast("cuda", enabled=apparaat == "cuda"):
        for x, _ in lader(rijen, False, batch * 2):
            vingers.append(model.vingerafdruk(x.to(apparaat)).float().cpu().numpy())
    np.savez(args.uit, bestanden=np.array([r["bestand"] for r in rijen]),
             vectoren=np.concatenate(vingers).astype(np.float32))
    test = [r for r in rijen if r["split"] == "test"]
    log(f"Ter info, alleen de fine-tune-kop op de testfoto's: {100 * evalueer(test, batch):.1f}% land goed")
    log(f"Klaar: {args.uit}")


if __name__ == "__main__":
    main()
