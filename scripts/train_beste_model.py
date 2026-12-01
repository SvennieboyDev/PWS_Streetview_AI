"""
Beste model (ontwerpcyclus 1, uitgebreid): StreetCLIP-vingerafdrukken met
drie bouwstenen die samen één kansverdeling over de trainingsfoto's maken.

  1. Gelijkenis (kNN, zacht): hoe sterk lijkt de testfoto op elke
     trainingsfoto? Twee soorten gelijkenis worden opgeteld:
       - de ruwe StreetCLIP-gelijkenis (visueel);
       - een geleerde "geografische" gelijkenis: een extra laag die de
         vingerafdrukken zo omvormt dat foto's die dicht bij elkaar zijn
         gemaakt ook op elkaar gaan lijken (metric learning).
  2. Vakjesmodel: een klein neuraal netwerk (MLP met één verborgen laag)
     dat tegelijk voorspelt in welk vakje de foto ligt bij vier
     vakgroottes (25, 50, 100 en 200 vakjes via k-means), met haversine
     label smoothing.
  3. Piek zoeken: per foto wordt de plek gekozen waar de meeste kans
     samenkomt binnen een straal van 30 km (in plaats van het gemiddelde,
     dat naar het midden van het land trekt).

Alle instellingen hieronder zijn gekozen met 5-voudige kruisvalidatie op de
5000 trainingsfoto's (gegroepeerd per zoekpunt). De testset is daarbij niet
gebruikt; die komt pas aan het eind één keer aan bod.

LET OP — MAKER-LEKKAGE: 248 van de 250 testfoto's zijn gemaakt door iemand
(Mapillary-gebruiker) die ook in de trainingsset zit. Het model blijkt voor
een groot deel de camera/maker te herkennen (dashcam-balk, motorkap,
kleurinstellingen) in plaats van de omgeving. Daarom berekent dit script
twee scores:
  - "Beste model (bekende maker)": gewoon getraind op alle trainingsfoto's.
    Te rooskleurig, omdat de makers van de testfoto's in de training zitten.
  - "Beste model (onbekende maker)": de EERLIJKE score. De testmakers worden
    in 5 groepen verdeeld; voor elke groep wordt getraind zonder de
    trainingsfoto's van die makers. Zo ziet het model nooit een maker die
    het al kent — net als bij een echt willekeurige foto.

Benodigd: dezelfde omgeving als train_eigen_model.py (torch, scikit-learn,
matplotlib) en de vingerafdrukken in embeddings/ (train.npz en test.npz,
gemaakt door train_eigen_model.py met StreetCLIP).

Gebruik (in de projectmap):
  python scripts/train_beste_model.py
  python scripts/train_beste_model.py --trainset trainset_v2
    (= train op data/trainset_v2 met data/embeddings/trainset_v2_crop.npz, test met
     data/embeddings/testset_crop.npz, resultaten in resultaten/trainset_v2/)

Duur: een paar minuten op een gewone laptop.
Uitvoer in resultaten_beste/: samenvatting.csv, vergelijking.csv,
voorspellingen.csv, fout_cumulatief.png en kaart_fouten.png.
"""

import argparse
import csv
import json
import math
import random
import statistics
from math import comb
from pathlib import Path

# Altijd vanuit de projectmap werken (de map boven scripts/), waar je het script ook start
import os as _os
_os.chdir(Path(__file__).resolve().parent.parent)

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

import evalueer_modellen as ev
from mapillary_testset import laad_provincies

# ---------------- Instellingen (gekozen met kruisvalidatie) ----------------
UIT = Path("resultaten/beste_model")
EMB = Path("data/embeddings")
SEED = 0

T_RUW = 0.015           # scherpte van de ruwe StreetCLIP-gelijkenis
T_GEO = 0.03            # scherpte van de geografische gelijkenis
GEO_DIM, GEO_SIGMA, GEO_EPOCHS = 256, 10.0, 60

KORRELS = [25, 50, 100, 200]   # vakgroottes (aantal k-means-vakjes)
MLP_VERBORGEN, MLP_DROPOUT, MLP_EPOCHS = 1024, 0.3, 150
MLP_TAU_KM, MLP_WD = 50.0, 1e-2
MLP_SEEDS = (0,)
BETA = 3.0              # gewicht van het vakjesmodel t.o.v. de gelijkenis

PIEK_STRAAL_KM, PIEK_TOP = 30.0, 300
# ---------------------------------------------------------------------------

torch.manual_seed(SEED)


def lees(csvpad, npzpad):
    with np.load(npzpad) as z:
        emb = dict(zip(z["bestanden"].tolist(), np.array(z["vectoren"], dtype=np.float32)))
    rijen = [{**r, "lat": float(r["lat"]), "lon": float(r["lon"])}
             for r in csv.DictReader(open(csvpad, encoding="utf-8")) if r["bestand"] in emb]
    X = np.stack([emb[r["bestand"]] for r in rijen])
    return rijen, X


def afstanden(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1)[:, None], np.radians(lat2)[None, :]
    dl = np.radians(lon2)[None, :] - np.radians(lon1)[:, None]
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# ---------- Bouwsteen 1b: geografische gelijkenis (metric learning) ----------

class GeoProjectie:
    def fit(self, X, lat, lon, batch=1024):
        torch.manual_seed(SEED)
        self.gem, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - self.gem) / self.sd, dtype=torch.float32)
        D = torch.tensor(afstanden(lat, lon, lat, lon), dtype=torch.float32)
        self.net = torch.nn.Linear(X.shape[1], GEO_DIM)
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-3)
        for _ in range(GEO_EPOCHS):
            perm = torch.randperm(len(X))
            for s in range(0, len(X), batch):
                b = perm[s:s + batch]
                z = F.normalize(self.net(Xt[b]), dim=1)
                eye = torch.eye(len(b), dtype=torch.bool)
                logit = (z @ z.T / 0.05).masked_fill(eye, -1e9)
                # Doel: hoe dichterbij een andere foto, hoe meer hij moet lijken
                doel = (-D[b][:, b] / GEO_SIGMA).masked_fill(eye, -1e9)
                verlies = -(torch.softmax(doel, 1) * torch.log_softmax(logit, 1)).sum(1).mean()
                opt.zero_grad(); verlies.backward(); opt.step()
        return self

    def transform(self, X):
        with torch.no_grad():
            z = self.net(torch.tensor((X - self.gem) / self.sd, dtype=torch.float32))
            return F.normalize(z, dim=1).numpy()


# ---------- Bouwsteen 2: vakjesmodel (MLP, meerdere vakgroottes) ----------

def kmeans_vakjes(lat, lon, n, seed):
    s = math.cos(math.radians(52.2))
    lab = KMeans(n_clusters=n, n_init=4, random_state=seed).fit(np.stack([lat, lon * s], 1)).labels_
    mid = np.array([[lat[lab == c].mean(), lon[lab == c].mean()] for c in range(n)])
    return lab, mid


def vakjes_logkans(Xa, lat, lon, Xb):
    """Gemiddelde log-kans per trainingsfoto (via het vakje waarin die ligt)."""
    logp, n = np.zeros((len(Xb), len(Xa))), 0
    for seed in MLP_SEEDS:
        torch.manual_seed(seed)
        ind = [kmeans_vakjes(lat, lon, k, seed) for k in KORRELS]
        gem, sd = Xa.mean(0), Xa.std(0) + 1e-6
        Xt = torch.tensor((Xa - gem) / sd, dtype=torch.float32)
        doelen = []
        for _, mid in ind:
            d = afstanden(lat, lon, mid[:, 0], mid[:, 1])
            t = np.exp(-(d - d.min(1, keepdims=True)) / MLP_TAU_KM)   # label smoothing
            doelen.append(torch.tensor(t / t.sum(1, keepdims=True), dtype=torch.float32))
        romp = torch.nn.Sequential(torch.nn.Dropout(MLP_DROPOUT), torch.nn.Linear(Xa.shape[1], MLP_VERBORGEN),
                                   torch.nn.GELU(), torch.nn.Dropout(MLP_DROPOUT))
        koppen = torch.nn.ModuleList([torch.nn.Linear(MLP_VERBORGEN, len(m)) for _, m in ind])
        opt = torch.optim.AdamW(list(romp.parameters()) + list(koppen.parameters()), lr=5e-3, weight_decay=MLP_WD)
        for _ in range(MLP_EPOCHS):
            romp.train(); opt.zero_grad()
            z = romp(Xt)
            verlies = sum(-(Dk * torch.log_softmax(k(z), 1)).sum(1).mean() for k, Dk in zip(koppen, doelen))
            verlies.backward(); opt.step()
        romp.eval()
        with torch.no_grad():
            z = romp(torch.tensor((Xb - gem) / sd, dtype=torch.float32))
            for (lab, _), k in zip(ind, koppen):
                P = torch.softmax(k(z), 1).numpy()
                logp += np.log(P[:, lab] + 1e-12); n += 1
    return logp / n


# ---------- Bouwsteen 3: piek zoeken ----------

def piek_kiezen(C, lat, lon):
    D = afstanden(lat, lon, lat, lon)
    kern = np.exp(-0.5 * (D / PIEK_STRAAL_KM) ** 2).astype(np.float32)
    uit = np.zeros((len(C), 2))
    for i in range(len(C)):
        idx = np.argpartition(-C[i], PIEK_TOP)[:PIEK_TOP]
        j = idx[(kern[np.ix_(idx, idx)] @ C[i, idx]).argmax()]
        uit[i] = lat[j], lon[j]
    return uit


def voorspel(Xa, lat, lon, Xb):
    geo = GeoProjectie().fit(Xa, lat, lon)
    Sr = Xb @ Xa.T
    Sg = geo.transform(Xb) @ geo.transform(Xa).T
    L = (Sr - Sr.max(1, keepdims=True)) / T_RUW + (Sg - Sg.max(1, keepdims=True)) / T_GEO
    L = L + BETA * vakjes_logkans(Xa, lat, lon, Xb)
    C = np.exp(L - L.max(1, keepdims=True))
    return piek_kiezen(C / C.sum(1, keepdims=True), lat, lon)


# ---------- Evaluatie ----------

def vergelijk(fotos, a_pred, b_pred, naam_a, naam_b):
    fa = np.array([ev.afstand_km(f["lat"], f["lon"], p[0], p[1]) for f, p in zip(fotos, a_pred)])
    fb = np.array([ev.afstand_km(f["lat"], f["lon"], p[0], p[1]) for f, p in zip(fotos, b_pred)])
    idx = np.random.default_rng(0).integers(0, len(fotos), (10000, len(fotos)))
    verschil = np.median(fa[idx], 1) - np.median(fb[idx], 1)
    lo, hi = np.percentile(verschil, [2.5, 97.5])
    ja, jb = int(((fa <= 25) & (fb > 25)).sum()), int(((fa > 25) & (fb <= 25)).sum())
    n = ja + jb
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(max(ja, jb), n + 1)) / 2 ** n)
    return {"methode": naam_a, "tegen": naam_b,
            "verschil_mediaan_km": round(float(np.median(fa) - np.median(fb)), 1),
            "interval_95_laag": round(float(lo), 1), "interval_95_hoog": round(float(hi), 1),
            "dichterbij_%": round(100 * float((fa < fb).mean()), 1),
            "binnen_25km_model": int((fa <= 25).sum()), "binnen_25km_tegen": int((fb <= 25).sum()),
            "mcnemar_p_25km": float(f"{p:.2g}")}


def main():
    global UIT
    ap = argparse.ArgumentParser(description="Beste model trainen en eerlijk testen")
    ap.add_argument("--train-csv", default="data/trainset/trainset.csv")
    ap.add_argument("--train-emb", default=str(EMB / "train.npz"))
    ap.add_argument("--test-emb", default=str(EMB / "test.npz"))
    ap.add_argument("--uit", default=str(UIT))
    ap.add_argument("--trainset", help="kortweg, bijv. trainset_v2: gebruikt data/<naam>/<naam>.csv, "
                    "data/embeddings/<naam>_crop.npz en data/embeddings/testset_crop.npz")
    args = ap.parse_args()
    if args.trainset:
        n = args.trainset
        args.train_csv = f"data/{n}/{n}.csv"
        args.train_emb, args.test_emb = str(EMB / f"{n}_crop.npz"), str(EMB / "testset_crop.npz")
        if args.uit == str(UIT):
            args.uit = f"resultaten/{n}"
    UIT = Path(args.uit)
    UIT.mkdir(parents=True, exist_ok=True)
    provincies = laad_provincies()
    train, Xa = lees(args.train_csv, args.train_emb)
    test, Xb = lees(ev.CSV_BESTAND, args.test_emb)
    lat = np.array([f["lat"] for f in train]); lon = np.array([f["lon"] for f in train])
    print(f"{len(train)} trainingsfoto's, {len(test)} testfoto's. Trainen...")

    pred = voorspel(Xa, lat, lon, Xb)

    # Eerlijke score: per groep testmakers trainen zonder die makers
    m_tr = np.array([f["maker"] for f in train]); m_te = np.array([f["maker"] for f in test])
    overlap = set(m_tr) & set(m_te)
    print(f"Makers in zowel training als test: {len(overlap)} "
          f"({'score hieronder is direct eerlijk' if not overlap else 'eerlijke variant wordt apart berekend'})")
    pred_eerlijk = None
    if overlap:
        tel = {}
        for m in m_te:
            tel[m] = tel.get(m, 0) + 1
        vul, groep_van = [0] * 5, {}
        for m in sorted(tel, key=lambda m: (-tel[m], m)):       # grootste makers eerst verdelen
            i = int(np.argmin(vul)); groep_van[m] = i; vul[i] += tel[m]
        pred_eerlijk = np.zeros((len(test), 2))
        for i in range(5):
            makers_i = [m for m, g in groep_van.items() if g == i]
            a = ~np.isin(m_tr, makers_i); v = np.isin(m_te, makers_i)
            if v.any():
                pred_eerlijk[v] = voorspel(Xa[a], lat[a], lon[a], Xb[v])
                print(f"  eerlijke test, groep {i+1}/5: {v.sum()} testfoto's, {a.sum()} trainingsfoto's")

    def als_methode(p):
        return [(float(a), float(b), ev.provincie_van(float(a), float(b), provincies), "") for a, b in p]

    if pred_eerlijk is not None:
        naam = "Beste model (onbekende maker)"
        methoden = {naam: als_methode(pred_eerlijk),
                    "Beste model (bekende maker)": als_methode(pred)}
    else:
        naam = "Beste model"
        methoden = {naam: als_methode(pred)}
    # Vorige beste (uit train_eigen_model.py), als die er is
    vorige = {}
    pad = Path("resultaten/eigen_model/voorspellingen.csv")
    if pad.exists():
        for r in csv.DictReader(open(pad, encoding="utf-8")):
            if r["methode"] == "Eigen: slim + verfijning":
                vorige[r["bestand"]] = (float(r["voorspelde_lat"]), float(r["voorspelde_lon"]),
                                        r["voorspelde_provincie"], "")
    if all(f["bestand"] in vorige for f in test):
        methoden["Vorige beste"] = [vorige[f["bestand"]] for f in test]
    mid_lat = statistics.mean(f["lat"] for f in test); mid_lon = statistics.mean(f["lon"] for f in test)
    methoden["Middelpunt (baseline)"] = [(mid_lat, mid_lon, ev.provincie_van(mid_lat, mid_lon, provincies), "")] * len(test)

    regels, details = ev.samenvatten(test, methoden)
    ev.schrijf_csv(UIT / "samenvatting.csv", regels)
    ev.schrijf_csv(UIT / "voorspellingen.csv", details)
    verg = [vergelijk(test, [m[:2] for m in methoden[naam]], [m[:2] for m in methoden[t]], naam, t)
            for t in methoden if t != naam]
    ev.schrijf_csv(UIT / "vergelijking.csv", verg)
    ev.print_tabel(regels)
    for r in verg:
        print(f"  tegen {r['tegen']:<34} {r['verschil_mediaan_km']:+.1f} km "
              f"[{r['interval_95_laag']:+.1f}, {r['interval_95_hoog']:+.1f}], "
              f"binnen 25 km {r['binnen_25km_model']} vs {r['binnen_25km_tegen']} (p = {r['mcnemar_p_25km']})")

    import matplotlib
    matplotlib.use("Agg")
    ev.KLEUREN.clear()
    ev.KLEUREN.update({k: c for k, c in [(naam, "#2a78d6"), ("Beste model (bekende maker)", "#eb6834"),
                                         ("Vorige beste", "#1baf7a")] if k in methoden})
    ev.grafiek_cumulatief(regels, UIT / "fout_cumulatief.png")
    ev.kaart_fouten(test, methoden, regels, provincies, UIT / "kaart_fouten.png")
    print(f"\nKlaar. Alles staat in '{UIT}/'.")


if __name__ == "__main__":
    main()
