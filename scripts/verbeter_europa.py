"""
Het Europa-landmodel zo goed mogelijk maken, tot een vaste eindtijd.

  python scripts/verbeter_europa.py --tot 20:30

Stappen:
  1. Zinvolle foto's herkennen. StreetCLIP vergelijkt elke foto met korte
     beschrijvingen van zinvolle beelden (weg, bord, straat, landschap) en van
     nietszeggende beelden (close-up van bomen, nacht, wazig, auto-interieur).
     Lijkt een foto meer op de tweede groep, dan heet hij 'nietszeggend'.
  2. Zoeken naar het beste model, tot vlak voor de eindtijd. Steeds een nieuwe
     combinatie van instellingen (logistische regressie of een klein neuraal
     netwerk; wel of niet trainen zonder nietszeggende foto's). Elke combinatie
     wordt gemeten met kruisvalidatie op makers: de validatiefoto's komen dus
     altijd van makers die het model niet zag.
  3. De beste modellen samenvoegen (ensemble) en combineren met de StreetCLIP-
     landnamen. Ook dat wordt alleen op de validatie gekozen.
  4. Eén keer testen op de testfoto's: op alle testfoto's en apart op alleen de
     zinvolle testfoto's.

Uitvoer in resultaten/europa_beste/.
"""

import argparse
import csv
import json
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

import os
os.chdir(Path(__file__).resolve().parent.parent)

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import train_europa as te
from landmodellen import Ensemble, MLPLand

ZINVOL = ["a photo of a road", "a road with traffic signs", "a street with houses",
          "a village street", "a city street with buildings", "a highway with road markings",
          "a country road through fields", "a wide landscape with a road", "a mountain road",
          "a road with a bollard and a road sign"]
NIETSZEGGEND = ["a close-up photo of trees and bushes", "a photo of dense forest without a road",
                "a very dark photo taken at night", "a blurry photo", "a photo of only the sky",
                "a photo of the inside of a car", "a close-up photo of a wall",
                "a close-up photo of grass", "a photo inside a tunnel or parking garage",
                "an overexposed white photo"]
VOUWEN = 4


def log(t):
    print(f"[{datetime.now():%H:%M:%S}] {t}", flush=True)


def eindtijd(tekst):
    u, m = map(int, tekst.split(":"))
    e = datetime.now().replace(hour=u, minute=m, second=0, microsecond=0)
    return (e if e > datetime.now() else e + timedelta(days=1)).timestamp()


def tekst_vingerafdrukken(zinnen):
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained("geolocal/StreetCLIP").eval()
    proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
    with torch.no_grad():
        t = model.get_text_features(**proc(text=zinnen, return_tensors="pt", padding=True))
        t = getattr(t, "pooler_output", t)
        return F.normalize(t.float(), dim=1).numpy()


def log_softmax(S):
    S = S - S.max(1, keepdims=True)
    return S - np.log(np.exp(S).sum(1, keepdims=True))


# ---------------- modellen ----------------

def train_mlp(Z, y, klassen, cfg):
    torch.manual_seed(cfg["seed"])
    yi = torch.tensor([klassen.index(c) for c in y])
    Zt = torch.tensor(Z, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Dropout(cfg["in_drop"]), torch.nn.Linear(Z.shape[1], cfg["verborgen"]),
                              torch.nn.GELU(), torch.nn.Dropout(cfg["drop"]),
                              torch.nn.Linear(cfg["verborgen"], len(klassen)))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    stappen = cfg["epochs"] * ((len(Z) + 255) // 256)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=stappen)
    net.train()
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(len(Z))
        for s in range(0, len(Z), 256):
            b = perm[s:s + 256]
            verlies = F.cross_entropy(net(Zt[b]), yi[b], label_smoothing=cfg["smooth"])
            opt.zero_grad(); verlies.backward(); opt.step(); plan.step()
    l1, l2 = net[1], net[4]
    return MLPLand(l1.weight.detach().numpy().T.copy(), l1.bias.detach().numpy().copy(),
                   l2.weight.detach().numpy().T.copy(), l2.bias.detach().numpy().copy(), klassen)


def train_model(Z, y, klassen, cfg):
    if cfg["soort"] == "lr":
        return LogisticRegression(C=cfg["C"], max_iter=3000).fit(Z, y)
    return train_mlp(Z, y, klassen, cfg)


def proba(model, Z, klassen):
    P = np.full((len(Z), len(klassen)), 1e-9)
    P[:, [klassen.index(c) for c in model.classes_]] = model.predict_proba(Z)
    return P


def willekeurige_cfg(rng):
    filt = rng.random() < 0.4
    if rng.random() < 0.2:
        return {"soort": "lr", "C": rng.choice([0.003, 0.006, 0.01, 0.02, 0.04]), "filter": filt}
    return {"soort": "mlp", "verborgen": rng.choice([256, 512, 1024, 2048]),
            "in_drop": rng.choice([0.0, 0.1, 0.2, 0.3]), "drop": rng.choice([0.2, 0.3, 0.4, 0.5, 0.6]),
            "wd": rng.choice([1e-4, 1e-3, 1e-2, 5e-2, 1e-1]), "lr": rng.choice([3e-4, 1e-3, 3e-3]),
            "epochs": rng.choice([20, 40, 60, 100, 150]), "smooth": rng.choice([0.0, 0.1, 0.2]),
            "seed": rng.randrange(10 ** 6), "filter": filt}


# ---------------- ensemble kiezen ----------------

def kies_ensemble(oofs, T, y_idx, max_stappen=20):
    """Greedy ensemble (Caruana e.a., 2004): telkens het model toevoegen dat de
    validatie-score het meest verhoogt; ook het gewicht van de StreetCLIP-tekst kiezen."""
    alfas = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)

    def score(P):
        L = np.log(P + 1e-9)
        uit = [((L + a * T).argmax(1) == y_idx).mean() for a in alfas]
        return max(uit), alfas[int(np.argmax(uit))]

    gekozen, som = [], None
    beste = (-1, 0.0)
    for _ in range(max_stappen):
        kand = None
        for i, P in enumerate(oofs):
            nieuw = P if som is None else som + P
            s, a = score(nieuw / (len(gekozen) + 1))
            if kand is None or s > kand[0]:
                kand = (s, a, i)
        if kand[0] <= beste[0] + 1e-9 and gekozen:
            break
        gekozen.append(kand[2]); som = oofs[kand[2]] if som is None else som + oofs[kand[2]]
        beste = (kand[0], kand[1])
    return gekozen, beste[1], beste[0]


# ---------------- figuur: gefilterde foto's ----------------

def voorbeelden(rijen, scores, pad, n=8):
    import matplotlib.pyplot as plt
    from PIL import Image
    volgorde = np.argsort(scores)
    groepen = [("Nietszeggend (laagste score)", volgorde[:n]), ("Zinvol (hoogste score)", volgorde[-n:][::-1])]
    fig, assen = plt.subplots(2, n, figsize=(2.6 * n, 5.6), dpi=120)
    for r, (titel, idx) in enumerate(groepen):
        for ax, i in zip(assen[r], idx):
            with Image.open(Path("data/europa") / rijen[i]["bestand"]) as img:
                img = img.convert("RGB"); w, h = img.size
                ax.imshow(img.crop((0, int(h * 0.05), w, int(h * 0.80))))
            ax.set_xticks([]); ax.set_yticks([])
        assen[r][0].set_ylabel(titel, fontsize=11)
    fig.tight_layout(); fig.savefig(pad, bbox_inches="tight", facecolor="white"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Europa-landmodel verbeteren tot een eindtijd")
    ap.add_argument("--tot", default="20:30")
    ap.add_argument("--csv", default="data/europa/europa.csv")
    ap.add_argument("--emb", default="data/embeddings/europa_crop.npz")
    ap.add_argument("--info-emb", default="data/embeddings/europa_crop.npz",
                    help="vingerafdrukken voor het zinvol/nietszeggend-filter (gewone StreetCLIP)")
    ap.add_argument("--landen", default="data/kaarten/europa_landen.geojson")
    ap.add_argument("--uit", default="resultaten/europa_beste")
    args = ap.parse_args()
    eind = eindtijd(args.tot)
    uit = Path(args.uit); uit.mkdir(parents=True, exist_ok=True)
    log(f"Eindtijd: {datetime.fromtimestamp(eind):%H:%M}")

    # Gegevens
    with np.load(args.emb) as z:
        emb = dict(zip(z["bestanden"].tolist(), np.array(z["vectoren"], dtype=np.float32)))
    rijen = [r for r in csv.DictReader(open(args.csv, encoding="utf-8")) if r["bestand"] in emb]
    X = np.stack([emb[r["bestand"]] for r in rijen])
    tr = np.array([r["split"] == "train" for r in rijen])
    A = [r for r, t in zip(rijen, tr) if t]; B = [r for r, t in zip(rijen, tr) if not t]
    Xa, Xb = X[tr], X[~tr]
    ya, yb = np.array([r["land"] for r in A]), np.array([r["land"] for r in B])
    makers = np.array([r["maker"] for r in A])
    assert not ({r["maker"] for r in A} & {r["maker"] for r in B}), "makers in train en test!"
    klassen = sorted(set(ya))
    log(f"Training {len(A)} foto's, test {len(B)} foto's, {len(klassen)} landen")

    # Tekst: landnamen en zinvol/nietszeggend
    landen = te.lees_landen(args.landen)
    naam_van = {r["land"]: r["land_naam"] for r in rijen}
    t_land = tekst_vingerafdrukken([f"A Street View photo in {landen[c]['engels']}." for c in klassen])
    t_zin, t_niet = tekst_vingerafdrukken(ZINVOL), tekst_vingerafdrukken(NIETSZEGGEND)
    with np.load(args.info_emb) as z:
        emb_info = dict(zip(z["bestanden"].tolist(), np.array(z["vectoren"], dtype=np.float32)))
    Xi = np.stack([emb_info.get(r["bestand"], emb[r["bestand"]]) for r in rijen])
    info = (Xi @ t_zin.T).max(1) - (Xi @ t_niet.T).max(1)
    zinvol = info >= 0
    za, zb = zinvol[tr], zinvol[~tr]
    log(f"Nietszeggend: {100 * (~za).mean():.1f}% van de training, {100 * (~zb).mean():.1f}% van de test")
    voorbeelden(B, info[~tr], uit / "zinvol_of_nietszeggend.png")
    with open(uit / "zinvol_score.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["bestand", "split", "land", "score", "zinvol"])
        for r, s in zip(rijen, info):
            w.writerow([r["bestand"], r["split"], r["land"], f"{s:.4f}", int(s >= 0)])

    gem, sd = Xa.mean(0), Xa.std(0) + 1e-6
    Za, Zb = (Xa - gem) / sd, (Xb - gem) / sd
    Ta, Tb = log_softmax(100 * Xa @ t_land.T), log_softmax(100 * Xb @ t_land.T)
    ya_idx = np.array([klassen.index(c) for c in ya])
    vouwen = list(GroupKFold(n_splits=VOUWEN).split(Za, ya, makers))

    # Zoeken
    rng = random.Random(0)
    proeven = [{"soort": "lr", "C": 0.01, "filter": False},
               {"soort": "mlp", "verborgen": 1024, "in_drop": 0.1, "drop": 0.5, "wd": 1e-2, "lr": 1e-3,
                "epochs": 60, "smooth": 0.1, "seed": 1, "filter": False}]
    oofs, cfgs, duren, geschiedenis = [], [], [], []
    while True:
        cfg = proeven.pop(0) if proeven else willekeurige_cfg(rng)
        start = time.time()
        P = np.zeros((len(Za), len(klassen)))
        for a, b in vouwen:
            if cfg["filter"]:
                a = a[za[a]]
            P[b] = proba(train_model(Za[a], ya[a], klassen, cfg), Za[b], klassen)
        duur = time.time() - start
        acc = (P.argmax(1) == ya_idx).mean()
        oofs.append(P); cfgs.append(cfg); duren.append(duur)
        geschiedenis.append({**cfg, "validatie_land_goed_%": round(100 * acc, 2), "seconden": round(duur)})
        log(f"#{len(cfgs):<3} {100 * acc:5.1f}%  ({duur:.0f} s)  {json.dumps(cfg)}")
        # Stoppen als er net genoeg tijd over is voor het eindmodel (ruime schatting:
        # de 8 traagste modellen opnieuw trainen + ensemble kiezen + testen)
        nodig = sum(sorted(duren)[-8:]) / VOUWEN * 1.5 + max(duren) + 60 + 0.5 * len(oofs)
        if time.time() + nodig > eind:
            break
    log("Ensemble kiezen...")
    gekozen, alfa, s = kies_ensemble(oofs, Ta, ya_idx)
    with open(uit / "zoektocht.csv", "w", newline="", encoding="utf-8") as f:
        sleutels = sorted({k for g in geschiedenis for k in g})
        w = csv.DictWriter(f, fieldnames=sleutels); w.writeheader(); w.writerows(geschiedenis)
    log(f"{len(cfgs)} combinaties geprobeerd. Ensemble van {len(gekozen)} keer "
        f"({len(set(gekozen))} verschillende), tekstgewicht {alfa}, validatie {100 * s:.1f}%")

    # Eindmodel op alle trainingsfoto's
    modellen = {}
    for i in set(gekozen):
        a = np.where(za)[0] if cfgs[i]["filter"] else np.arange(len(Za))
        modellen[i] = train_model(Za[a], ya[a], klassen, cfgs[i])
    ens = Ensemble([modellen[i] for i in sorted(set(gekozen))],
                   [gekozen.count(i) for i in sorted(set(gekozen))], klassen)
    beste_enkel = max(range(len(cfgs)), key=lambda i: geschiedenis[i]["validatie_land_goed_%"])
    lr_basis = LogisticRegression(C=0.01, max_iter=3000).fit(Za, ya)

    # Testen
    def meet(naam, L):
        top = np.argsort(-L, 1)
        goed1 = np.array(klassen)[top[:, 0]] == yb
        goed3 = (np.array(klassen)[top[:, :3]] == yb[:, None]).any(1)
        return {"methode": naam,
                "land_goed_alle_%": round(100 * goed1.mean(), 1), "top3_alle_%": round(100 * goed3.mean(), 1),
                "land_goed_zinvol_%": round(100 * goed1[zb].mean(), 1),
                "top3_zinvol_%": round(100 * goed3[zb].mean(), 1)}, goed1

    regels = []
    regels.append(meet("Altijd meest voorkomende land",
                       np.tile(np.eye(len(klassen))[klassen.index(max(klassen, key=list(ya).count))], (len(yb), 1)))[0])
    regels.append(meet("StreetCLIP zonder training", Tb)[0])
    regels.append(meet("Logistische regressie (zoals ronde 2)", np.log(proba(lr_basis, Zb, klassen)))[0])
    L_ens = np.log(ens.predict_proba(Zb) + 1e-9)
    regels.append(meet("Ensemble", L_ens)[0])
    r_eind, goed = meet("Ensemble + StreetCLIP-tekst (eindmodel)", L_ens + alfa * Tb)
    regels.append(r_eind)
    with open(uit / "resultaten.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(regels[0])); w.writeheader(); w.writerows(regels)

    # Per land en kaart
    per_land = {}
    for c in sorted(set(yb)):
        m = yb == c
        per_land[c] = {"land": naam_van[c], "testfotos": int(m.sum()),
                       "land_goed_%": round(100 * float(goed[m].mean()), 1),
                       "land_goed_zinvol_%": round(100 * float(goed[m & zb].mean()), 1) if (m & zb).any() else ""}
    with open(uit / "per_land.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(per_land.values()))))
        w.writeheader(); w.writerows(sorted(per_land.values(), key=lambda r: -r["land_goed_%"]))
    if landen:
        te.kaart(landen, {c: v["land_goed_%"] for c, v in per_land.items()}, uit / "kaart_land_goed.png")

    import joblib
    joblib.dump({"lr": ens, "gem": gem, "sd": sd, "namen": naam_van, "alfa": alfa, "tekst": t_land,
                 "t_zinvol": t_zin, "t_nietszeggend": t_niet}, uit / "landmodel.joblib")

    print(f"\n{'Methode':<42}{'alle testfoto s':>18}{'alleen zinvolle':>18}")
    print(f"{'':<42}{'goed / top-3':>18}{'goed / top-3':>18}")
    for r in regels:
        print(f"{r['methode']:<42}{r['land_goed_alle_%']:>9}% / {r['top3_alle_%']:>4}%"
              f"{r['land_goed_zinvol_%']:>9}% / {r['top3_zinvol_%']:>4}%")
    print(f"\nTestfoto's: {len(yb)} (waarvan {int(zb.sum())} zinvol). Beste losse combinatie op "
          f"validatie: {geschiedenis[beste_enkel]['validatie_land_goed_%']}%.")
    log(f"Klaar. Zie {uit}/")


if __name__ == "__main__":
    main()
