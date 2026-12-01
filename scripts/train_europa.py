"""
Europa-model: voorspelt het land én de plek (in km) van een straatfoto.

Gebruikt dezelfde bouwstenen als train_beste_model.py (StreetCLIP-gelijkenis,
geografische projectie, vakjesmodel, piek zoeken), maar met schalen die bij
Europa passen. Daarnaast een apart landmodel (logistische regressie).

Eerlijke test: elke maker zit óf in de training óf in de test (kolom 'split'
in europa.csv, gemaakt door mapillary_europa.py). Het script controleert dat.

Stappen vooraf:
  python scripts/mapillary_europa.py
  python scripts/maak_vingerafdrukken.py europa

Daarna:
  python scripts/train_europa.py                      # zonder StreetCLIP zero-shot
  python scripts/train_europa.py --zero-shot          # ook StreetCLIP zonder training (landnamen als tekst)

Uitvoer in resultaten/europa/: tabel, per-land-tabel, voorspellingen,
een curve en een kaart.
"""

import argparse
import csv
import json
from pathlib import Path

# Altijd vanuit de projectmap werken (de map boven scripts/), waar je het script ook start
import os as _os
_os.chdir(Path(__file__).resolve().parent.parent)

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import train_beste_model as tb

# Schalen voor Europa (in Nederland: 10 / 50 / 30 km)
tb.GEO_SIGMA = 150.0
tb.MLP_TAU_KM = 200.0
tb.PIEK_STRAAL_KM = 150.0
tb.KORRELS = [50, 100, 200, 400]
GRENZEN = [25, 200, 750]
BETA_LAND = 1.0          # gewicht van het landmodel in het km-model


def lees_landen(pad):
    """Engelse en Nederlandse namen + polygonen per landcode uit Natural Earth."""
    if not Path(pad).exists():
        return {}
    data = json.loads(Path(pad).read_text(encoding="utf-8"))
    uit = {}
    for f in data["features"]:
        p = f["properties"]
        code = p.get("ISO_A2_EH") or p.get("ISO_A2")
        if p.get("CONTINENT") == "Europe":
            g = f["geometry"]
            uit[code] = {"engels": p["ADMIN"].replace("Republic of ", ""),
                         "naam": p.get("NAME_NL") or p["ADMIN"],
                         "polys": g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]}
    return uit


def kies_C(X, y, groepen):
    """Sterkte van de regularisatie kiezen met kruisvalidatie op makers."""
    beste = None
    for C in (0.01, 0.03, 0.1, 0.3):
        goed = []
        for a, b in GroupKFold(n_splits=4).split(X, y, groepen):
            m = LogisticRegression(C=C, max_iter=2000).fit(X[a], y[a])
            goed.append((m.predict(X[b]) == y[b]).mean())
        print(f"  C={C:<5} landnauwkeurigheid (validatie) {100 * np.mean(goed):.1f}%")
        if beste is None or np.mean(goed) > beste[1]:
            beste = (C, np.mean(goed))
    return beste[0]


def voorspel_index(Xa, lat, lon, Xb, extra=None):
    """Als tb.voorspel, maar geeft de index van de gekozen trainingsfoto terug
    en kan een extra log-kans per trainingsfoto (landmodel) meenemen."""
    geo = tb.GeoProjectie().fit(Xa, lat, lon)
    Sr = Xb @ Xa.T
    Sg = geo.transform(Xb) @ geo.transform(Xa).T
    L = (Sr - Sr.max(1, keepdims=True)) / tb.T_RUW + (Sg - Sg.max(1, keepdims=True)) / tb.T_GEO
    L = L + tb.BETA * tb.vakjes_logkans(Xa, lat, lon, Xb)
    uit = {"zonder landmodel": L}
    if extra is not None:
        uit["met landmodel"] = L + BETA_LAND * extra
    D = tb.afstanden(lat, lon, lat, lon)
    kern = np.exp(-0.5 * (D / tb.PIEK_STRAAL_KM) ** 2).astype(np.float32)
    res = {}
    for naam, L in uit.items():
        C = np.exp(L - L.max(1, keepdims=True)); C /= C.sum(1, keepdims=True)
        idx = np.zeros(len(C), int)
        for i in range(len(C)):
            top = np.argpartition(-C[i], tb.PIEK_TOP)[:tb.PIEK_TOP]
            idx[i] = top[(kern[np.ix_(top, top)] @ C[i, top]).argmax()]
        res[naam] = idx
    return res


def zero_shot_land(landcodes, landen, Xb):
    """StreetCLIP zonder training: welke landnaam past het best bij de foto?"""
    import torch
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained("geolocal/StreetCLIP").eval()
    proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
    zinnen = [f"A Street View photo in {landen[c]['engels']}." for c in landcodes]
    with torch.no_grad():
        t = model.get_text_features(**proc(text=zinnen, return_tensors="pt", padding=True))
        t = getattr(t, "pooler_output", t)
        t = torch.nn.functional.normalize(t.float(), dim=1).numpy()
    return np.array(landcodes), t                 # landcodes en tekst-vingerafdruk per land


def top3_goed(codes, scores, echt):
    """Zit het echte land bij de 3 landen met de hoogste score?"""
    top = np.asarray(codes)[np.argsort(-scores, 1)[:, :3]]
    return (top == np.asarray(echt)[:, None]).any(1)


def samenvatting(naam, fouten, land_goed=None, top3=None):
    f = np.asarray(fouten)
    r = {"methode": naam, "land_goed_%": "" if land_goed is None else round(100 * np.mean(land_goed), 1),
         "land_top3_%": "" if top3 is None else round(100 * np.mean(top3), 1),
         "mediane_fout_km": round(float(np.median(f)), 1) if len(f) else "",
         "gemiddelde_fout_km": round(float(np.mean(f)), 1) if len(f) else ""}
    for g in GRENZEN:
        r[f"binnen_{g}km_%"] = round(100 * float((f <= g).mean()), 1) if len(f) else ""
    return r


def grafiek(regels, pad):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    xs = np.logspace(0, np.log10(4000), 200)
    for naam, f in regels:
        f = np.sort(f)
        ax.plot(xs, 100 * np.searchsorted(f, xs, side="right") / len(f), lw=2, label=naam)
    ax.set_xscale("log")
    ticks = [1, 10, 25, 100, 200, 750, 2000]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks]); ax.minorticks_off()
    ax.set_xlim(1, 4000); ax.set_ylim(0, 100); ax.grid(True, alpha=0.3)
    ax.set_xlabel("Afstand tot de echte plek (km)"); ax.set_ylabel("Foto's binnen die afstand (%)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(pad, bbox_inches="tight"); plt.close(fig)


def kaart(landen, per_land, pad):
    """Kaart: per land het percentage testfoto's waarvan het land goed is."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Polygon
    cmap, norm = plt.get_cmap("viridis"), Normalize(0, 100)
    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    for code, info in landen.items():
        kleur = cmap(norm(per_land[code])) if code in per_land else "#dddddd"
        for poly in info["polys"]:
            ax.add_patch(Polygon(poly[0], closed=True, fc=kleur, ec="white", lw=0.4))
    ax.set_xlim(-25, 42); ax.set_ylim(34, 72); ax.set_aspect(1 / np.cos(np.radians(52)))
    ax.axis("off")
    cb = fig.colorbar(ScalarMappable(norm, cmap), ax=ax, shrink=0.5, pad=0.01)
    cb.set_label("Land goed voorspeld (%)")
    fig.savefig(pad, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Europa-model trainen en testen")
    ap.add_argument("--csv", default="data/europa/europa.csv")
    ap.add_argument("--emb", default="data/embeddings/europa_crop.npz")
    ap.add_argument("--landen", default="data/kaarten/europa_landen.geojson")
    ap.add_argument("--uit", default="resultaten/europa")
    ap.add_argument("--zero-shot", action="store_true")
    args = ap.parse_args()
    uit = Path(args.uit); uit.mkdir(parents=True, exist_ok=True)

    rijen, X = tb.lees(args.csv, args.emb)
    tr = np.array([r["split"] == "train" for r in rijen])
    A = [r for r, t in zip(rijen, tr) if t]; B = [r for r, t in zip(rijen, tr) if not t]
    Xa, Xb = X[tr], X[~tr]
    makers_a, makers_b = {r["maker"] for r in A}, {r["maker"] for r in B}
    print(f"Training: {len(A)} foto's ({len(makers_a)} makers) | test: {len(B)} foto's "
          f"({len(makers_b)} makers) | makers in beide: {len(makers_a & makers_b)}")
    assert not (makers_a & makers_b), "Er zitten makers in zowel training als test!"
    lat, lon = np.array([r["lat"] for r in A]), np.array([r["lon"] for r in A])
    tlat, tlon = np.array([r["lat"] for r in B]), np.array([r["lon"] for r in B])
    land_a, land_b = np.array([r["land"] for r in A]), np.array([r["land"] for r in B])
    landen = lees_landen(args.landen)
    naam_van = {r["land"]: r["land_naam"] for r in rijen}

    def fouten_van(plat, plon):
        return tb.afstanden(tlat, tlon, np.asarray(plat), np.asarray(plon)).diagonal()

    regels, lijnen, per_land_tabel = [], [], {}

    # Baselines
    meest = max(set(land_a), key=list(land_a).count)
    regels.append(samenvatting(f"Altijd meest voorkomende land", [], land_b == meest))
    d = tb.afstanden(lat, lon, lat, lon).sum(1)
    mid = (lat[d.argmin()], lon[d.argmin()])            # centrale trainingsfoto
    f_mid = fouten_van(np.full(len(B), mid[0]), np.full(len(B), mid[1]))
    regels.append(samenvatting("Altijd midden van Europa", f_mid))
    lijnen.append(("Altijd midden van Europa", f_mid))

    if args.zero_shot:
        print("StreetCLIP zero-shot...")
        codes = sorted(set(land_a) | set(land_b))
        zc, tekst = zero_shot_land(codes, landen, Xb)
        zscore = Xb @ tekst.T
        regels.append(samenvatting("StreetCLIP zonder training (land)", [], zc[zscore.argmax(1)] == land_b,
                                   top3_goed(zc, zscore, land_b)))

    # Landmodel
    print("Landmodel (logistische regressie), C kiezen:")
    gem, sd = Xa.mean(0), Xa.std(0) + 1e-6
    Za, Zb = (Xa - gem) / sd, (Xb - gem) / sd
    C = kies_C(Za, land_a, np.array([r["maker"] for r in A]))
    lr = LogisticRegression(C=C, max_iter=3000).fit(Za, land_a)
    P = lr.predict_proba(Zb)
    land_pred = lr.classes_[P.argmax(1)]
    regels.append(samenvatting("Landmodel", [], land_pred == land_b, top3_goed(lr.classes_, P, land_b)))
    model = {"lr": lr, "gem": gem, "sd": sd, "namen": naam_van}

    if args.zero_shot:
        # Combinatie: landmodel + StreetCLIP-tekst. Het gewicht (alfa) wordt gekozen op
        # de trainingsfoto's met kruisvalidatie op makers, dus zonder naar de test te kijken.
        print("Landmodel + StreetCLIP-tekst combineren, gewicht kiezen:")
        kol_z = [list(zc).index(c) for c in lr.classes_]

        def tekst_logkans(X):
            S = 100 * (X @ tekst.T)[:, kol_z]
            S = S - S.max(1, keepdims=True)
            return S - np.log(np.exp(S).sum(1, keepdims=True))

        oof = np.zeros((len(Za), len(lr.classes_)))
        for a, b in GroupKFold(n_splits=4).split(Za, land_a, np.array([r["maker"] for r in A])):
            m_ = LogisticRegression(C=C, max_iter=3000).fit(Za[a], land_a[a])
            oof[np.ix_(b, [list(lr.classes_).index(c) for c in m_.classes_])] = m_.predict_proba(Za[b])
        Ta = tekst_logkans(Xa)
        beste = (0.0, -1)
        for alfa in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
            acc = (lr.classes_[(np.log(oof + 1e-9) + alfa * Ta).argmax(1)] == land_a).mean()
            print(f"  alfa={alfa:<5} landnauwkeurigheid (validatie) {100 * acc:.1f}%")
            if acc > beste[1]:
                beste = (alfa, acc)
        alfa = beste[0]
        L = np.log(P + 1e-9) + alfa * tekst_logkans(Xb)
        land_pred = lr.classes_[L.argmax(1)]
        regels.append(samenvatting("Landmodel + StreetCLIP-tekst", [], land_pred == land_b,
                                   top3_goed(lr.classes_, L, land_b)))
        model.update(alfa=alfa, tekst=tekst[kol_z])
    import joblib      # bewaren voor demo_europa.py
    joblib.dump(model, uit / "landmodel.joblib")
    kol = {c: i for i, c in enumerate(lr.classes_)}
    extra = np.log(P[:, [kol[c] for c in land_a]] + 1e-9)    # log-kans van het land van elke trainingsfoto

    # km-model
    print("km-model trainen (kan even duren)...")
    idx = voorspel_index(Xa, lat, lon, Xb, extra)
    voorsp = {}
    for naam, label in (("zonder landmodel", "km-model"), ("met landmodel", "km-model + landmodel")):
        j = idx[naam]
        f = fouten_van(lat[j], lon[j])
        regels.append(samenvatting(label, f, land_a[j] == land_b))
        lijnen.append((label, f))
        voorsp[label] = (j, f)

    # Per land (beste km-model)
    j, f = voorsp["km-model + landmodel"]
    for c in sorted(set(land_b)):
        m = land_b == c
        per_land_tabel[c] = {"land": naam_van[c], "testfotos": int(m.sum()),
                             "land_goed_landmodel_%": round(100 * float((land_pred[m] == c).mean()), 1),
                             "land_goed_kmmodel_%": round(100 * float((land_a[j][m] == c).mean()), 1),
                             "mediane_fout_km": round(float(np.median(f[m])), 1)}

    # Opslaan
    with open(uit / "resultaten.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(regels[-1])); w.writeheader(); w.writerows(regels)
    with open(uit / "per_land.csv", "w", newline="", encoding="utf-8") as fh:
        rij0 = next(iter(per_land_tabel.values()))
        w = csv.DictWriter(fh, fieldnames=list(rij0))
        w.writeheader(); w.writerows(sorted(per_land_tabel.values(), key=lambda r: -r["land_goed_landmodel_%"]))
    with open(uit / "voorspellingen.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["bestand", "land", "lat", "lon", "land_landmodel", "land_kmmodel",
                    "voorspeld_lat", "voorspeld_lon", "fout_km"])
        for r, lp, jj, ff in zip(B, land_pred, j, f):
            w.writerow([r["bestand"], r["land"], r["lat"], r["lon"], lp, land_a[jj],
                        f"{lat[jj]:.5f}", f"{lon[jj]:.5f}", f"{ff:.1f}"])
    grafiek(lijnen, uit / "curve_europa.png")
    if landen:
        kaart(landen, {c: v["land_goed_landmodel_%"] for c, v in per_land_tabel.items()},
              uit / "kaart_land_goed.png")

    print(f"\n{'Methode':<36}{'land goed':>10}{'top-3':>8}{'mediaan':>10}" + "".join(f"{'<'+str(g)+'km':>9}" for g in GRENZEN))
    for r in regels:
        print(f"{r['methode']:<36}{str(r['land_goed_%']):>10}{str(r['land_top3_%']):>8}{str(r['mediane_fout_km']):>10}"
              + "".join(f"{str(r[f'binnen_{g}km_%']):>9}" for g in GRENZEN))
    print(f"\nKlaar. Zie {uit}/")


if __name__ == "__main__":
    main()
