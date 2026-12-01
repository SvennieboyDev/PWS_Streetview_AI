"""
Heatmaps: naar welke delen van de foto kijkt het Europa-model?

Methode: afdektest (occlusion, Zeiler & Fergus 2014). Een vervaagd vierkant schuift
over de foto. Voor elke plek meten we hoeveel de kans op het gekozen land daalt
als dat stuk verborgen is. Grote daling = belangrijk stuk (rood in de figuur).

  python scripts/heatmap_europa.py                     # 8 willekeurige zinvolle testfoto's
  python scripts/heatmap_europa.py --aantal 4 --seed 3
  python scripts/heatmap_europa.py --foto mijnfoto.jpg
  python scripts/heatmap_europa.py --gemiddeld 200     # gemiddelde over 200 testfoto's + tabel

Uitvoer in de map van het model (standaard resultaten/europa_beste_nacht):
heatmap_europa.png, en bij --gemiddeld ook heatmap_gemiddeld.png, heatmap_gemiddeld.csv
en heatmap_trefwoorden.csv (wat er het vaakst op de belangrijkste plek staat).
Werkt het snelst met een videokaart.
"""

import argparse
import csv
import random
from pathlib import Path

import os
os.chdir(Path(__file__).resolve().parent.parent)

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

GEMIDDELD = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
SPREIDING = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
RASTER = 12         # het beeld wordt in 12 x 12 vakjes verdeeld
BLOK = 3            # het afgedekte vierkant is 3 x 3 vakjes (een kwart van de breedte)
MIN_DALING = 3.0    # minder dan 3 procentpunt: geen enkel stuk is duidelijk belangrijk


# Wat kan er op de belangrijkste plek staan? (Engelse beschrijving voor StreetCLIP -> Nederlands trefwoord)
BEGRIPPEN = {
    "a road sign": "verkeersbord", "a direction sign above or beside a highway": "bewegwijzering",
    "a white roadside delineator post": "reflectorpaaltje", "a small kilometer marker post": "hectometerpaaltje",
    "a guardrail": "vangrail", "white road markings on asphalt": "wegmarkering",
    "a noise barrier wall": "geluidsscherm", "power lines and utility poles": "elektriciteitspalen",
    "a street lamp": "lantaarnpaal", "houses with red tile roofs": "huizen met pannendak",
    "a building": "gebouw", "a bus": "bus", "a truck": "vrachtwagen", "a car": "auto",
    "the dashboard or hood of a car": "dashboard/motorkap", "deciduous trees": "loofbomen",
    "pine trees": "naaldbomen", "trees with autumn leaves": "herfstbladeren", "bare trees in winter": "kale bomen",
    "mountains": "bergen", "rolling hills": "heuvels", "farmland": "akkers", "a green meadow": "weiland",
    "a dense forest": "bos", "the sky with clouds": "lucht", "a bridge or overpass": "brug/viaduct",
    "greenhouses or plastic tunnels": "kassen/folietunnels", "a concrete wall": "betonmuur",
    "dry grass and bushes": "droog gras en struiken", "a hedge": "heg", "a river or lake": "water",
}


def kies_model():
    for m in ("resultaten/europa_beste_nacht", "resultaten/europa_beste", "resultaten/europa_ronde2"):
        if (Path(m) / "landmodel.joblib").exists():
            return Path(m)
    raise SystemExit("Geen landmodel gevonden.")


def zoals_model_ziet(pad, grootte):
    """Bijsnijden (boven 5%, onder 20%), kortste kant naar 'grootte', midden uitsnijden."""
    with Image.open(pad) as img:
        img = img.convert("RGB")
    w, h = img.size
    img = img.crop((0, int(h * 0.05), w, int(h * 0.80)))
    w, h = img.size
    s = grootte / min(w, h)
    img = img.resize((max(grootte, round(w * s)), max(grootte, round(h * s))), Image.BICUBIC)
    w, h = img.size
    x0, y0 = (w - grootte) // 2, (h - grootte) // 2
    return np.asarray(img.crop((x0, y0, x0 + grootte, y0 + grootte)), dtype=np.float32) / 255.0


def kansen(X, m):
    P = m["lr"].predict_proba((X - m["gem"]) / m["sd"])
    if m.get("alfa"):
        S = 100 * (X @ m["tekst"].T)
        L = np.log(P + 1e-9) + m["alfa"] * (S - S.max(1, keepdims=True))
        P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    return P


def belangrijkheid(A, clip, m, apparaat, klasse=None):
    """A: foto (H x W x 3, 0..1). Geeft (kaart RASTER x RASTER met de daling van de kans
    in procentpunten, land-index, kans). Het afgedekte stuk wordt vervangen door een
    sterk vervaagde versie van zichzelf: de kleuren blijven, de details verdwijnen."""
    from PIL import ImageFilter
    g = A.shape[0]; vak = g // RASTER
    varianten, plekken = [A], []
    vaag = np.asarray(Image.fromarray((A * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(g / 20)),
                      dtype=np.float32) / 255.0
    for r in range(RASTER - BLOK + 1):
        for c in range(RASTER - BLOK + 1):
            B = A.copy()
            sl = (slice(r * vak, (r + BLOK) * vak), slice(c * vak, (c + BLOK) * vak))
            B[sl] = vaag[sl]
            varianten.append(B); plekken.append((r, c))
    x = (np.stack(varianten) - GEMIDDELD) / SPREIDING
    x = torch.from_numpy(x).permute(0, 3, 1, 2).to(apparaat)
    vingers = []
    with torch.no_grad(), torch.autocast("cuda", enabled=apparaat == "cuda"):
        for s in range(0, len(x), 25):
            v = clip.get_image_features(pixel_values=x[s:s + 25])
            vingers.append(F.normalize(getattr(v, "pooler_output", v).float(), dim=1).cpu().numpy())
    P = kansen(np.concatenate(vingers), m)
    k = int(P[0].argmax()) if klasse is None else klasse
    daling = 100 * (P[0, k] - P[1:, k])
    som, telling = np.zeros((RASTER, RASTER)), np.zeros((RASTER, RASTER))
    for (r, c), d in zip(plekken, daling):
        som[r:r + BLOK, c:c + BLOK] += d; telling[r:r + BLOK, c:c + BLOK] += 1
    beste = plekken[int(np.argmax(daling))]
    return som / telling, k, float(P[0, k]), P[0], beste


def trefwoorden(A, beste, clip, t_begrip, apparaat, n=2):
    """Wat staat er op de belangrijkste plek? Dat stuk (iets ruimer) uitsnijden en met
    StreetCLIP vergelijken met korte beschrijvingen. Dit zegt wat er op die plek
    te zien is, niet letterlijk hoe het model redeneert."""
    g = A.shape[0]; vak = g // RASTER
    r, c = beste
    mid_y, mid_x = (r + BLOK / 2) * vak, (c + BLOK / 2) * vak
    half = BLOK * vak * 0.75
    y0, y1 = int(max(0, mid_y - half)), int(min(g, mid_y + half))
    x0, x1 = int(max(0, mid_x - half)), int(min(g, mid_x + half))
    stuk = Image.fromarray((A[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((g, g), Image.BICUBIC)
    x = (np.asarray(stuk, dtype=np.float32) / 255.0 - GEMIDDELD) / SPREIDING
    x = torch.from_numpy(x[None]).permute(0, 3, 1, 2).to(apparaat)
    with torch.no_grad(), torch.autocast("cuda", enabled=apparaat == "cuda"):
        v = clip.get_image_features(pixel_values=x)
        v = F.normalize(getattr(v, "pooler_output", v).float(), dim=1).cpu().numpy()[0]
    score = v @ t_begrip.T
    namen = list(BEGRIPPEN.values())
    return [namen[i] for i in np.argsort(-score)[:n]], (x0, y0, x1, y1)


def vloeiend(kaart, grootte):
    return np.asarray(Image.fromarray(kaart.astype(np.float32)).resize((grootte, grootte), Image.BICUBIC))


def figuur(items, namen, klassen, uit, kolommen=4, schaal=20.0):
    """Elke foto naast dezelfde foto met heatmap. Eén vaste kleurschaal voor alle foto's:
    hoe roder, hoe meer procentpunt de kans daalt als dat stuk vervaagd wordt."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle
    n = len(items); k = min(kolommen // 2 * 2 or 2, 2 * n); per_rij = k // 2
    rijen = (n + per_rij - 1) // per_rij
    fig = plt.figure(figsize=(2.6 * k, 3.45 * rijen + 0.5), dpi=150)
    gs = fig.add_gridspec(2 * rijen + 1, k, height_ratios=[2.6, 0.8] * rijen + [0.12],
                          hspace=0.05, wspace=0.04, left=0.01, right=0.99, top=0.99, bottom=0.04)
    for i, it in enumerate(items):
        A, kaart, echt, P0 = it["A"], it["kaart"], it["echt"], it["P"]
        r, c = divmod(i, per_rij)
        h = np.clip(vloeiend(kaart, A.shape[0]), 0, None)
        for j, met in enumerate((False, True)):
            ax = fig.add_subplot(gs[2 * r, 2 * c + j]); ax.set_xticks([]); ax.set_yticks([])
            ax.imshow(A)
            if met:
                ax.imshow(np.full_like(h, 0.0), cmap="gray", alpha=0.35, vmin=0, vmax=1)   # foto iets dimmen
                ax.imshow(h, cmap="Reds", vmin=0, vmax=schaal, alpha=np.clip(h / schaal, 0, 1) * 0.85)
                x0, y0, x1, y1 = it["kader"]
                if kaart.max() >= MIN_DALING:
                    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.6, ls="--"))
        tx = fig.add_subplot(gs[2 * r + 1, 2 * c:2 * c + 2]); tx.axis("off")
        top = np.argsort(-P0)[:3]
        y = 0.95
        if echt:
            tx.text(0, y, f"Echt: {namen.get(echt, echt)}", fontsize=9.5, fontweight="bold", va="top",
                    transform=tx.transAxes); y -= 0.27
        delen = [f"{j + 1}. {namen.get(klassen[i_], klassen[i_])} {100 * P0[i_]:.0f}%" for j, i_ in enumerate(top)]
        tx.text(0, y, "Model: " + "   ".join(delen), fontsize=9, va="top", transform=tx.transAxes); y -= 0.27
        uitleg = ("In het kader: " + ", ".join(it["woorden"]) if kaart.max() >= MIN_DALING else
                  "Geen stuk duidelijk belangrijk: het model gebruikt het geheel")
        tx.text(0, y, uitleg, fontsize=9, va="top", color="#555555", transform=tx.transAxes)
    cax = fig.add_subplot(gs[-1, 1:k - 1] if k > 2 else gs[-1, :])
    cb = fig.colorbar(ScalarMappable(Normalize(0, schaal), "Reds"), cax=cax, orientation="horizontal")
    cb.set_label(f"Daling van de kans op de eerste keuze als dat stuk vervaagd wordt (procentpunt, {schaal:g}+ = donkerst). "
                 "Kader: belangrijkste stuk.", fontsize=9)
    fig.savefig(uit, bbox_inches="tight", facecolor="white"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Heatmaps van het Europa-model (afdektest)")
    ap.add_argument("--aantal", type=int, default=8)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--foto", nargs="+")
    ap.add_argument("--gemiddeld", type=int, default=0, help="gemiddelde heatmap over zoveel testfoto's")
    ap.add_argument("--alle", action="store_true", help="ook nietszeggende testfoto's meenemen")
    ap.add_argument("--model")
    ap.add_argument("--schaal", type=float, default=20.0, help="procentpunt dat bij het donkerste rood hoort")
    args = ap.parse_args()
    map_ = Path(args.model) if args.model else kies_model()
    m = joblib.load(map_ / "landmodel.joblib")
    klassen, namen = list(m["lr"].classes_), m["namen"]
    apparaat = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Model: {map_}  |  rekent op: {apparaat}")

    from transformers import CLIPModel, CLIPProcessor
    clip = CLIPModel.from_pretrained("geolocal/StreetCLIP").eval().to(apparaat)
    proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
    with torch.no_grad():
        t = clip.get_text_features(**{k_: v.to(apparaat) for k_, v in proc(
            text=[f"a photo of {b}." for b in BEGRIPPEN], return_tensors="pt", padding=True).items()})
        t_begrip = F.normalize(getattr(t, "pooler_output", t).float(), dim=1).cpu().numpy()
    grootte = clip.config.vision_config.image_size

    if args.foto:
        fotos = [(Path(p), None) for p in args.foto]
    else:
        rijen = [r for r in csv.DictReader(open("data/europa/europa.csv", encoding="utf-8")) if r["split"] == "test"]
        if not args.alle and "t_zinvol" in m:
            with np.load("data/embeddings/europa_crop.npz") as z:
                emb = dict(zip(z["bestanden"].tolist(), np.array(z["vectoren"])))
            rijen = [r for r in rijen if r["bestand"] in emb and (emb[r["bestand"]] @ m["t_zinvol"].T).max()
                     >= (emb[r["bestand"]] @ m["t_nietszeggend"].T).max()]
        n = args.gemiddeld or args.aantal
        fotos = [(Path("data/europa") / r["bestand"], r["land"])
                 for r in random.Random(args.seed).sample(rijen, min(n, len(rijen)))]

    items = []
    for i, (pad, echt) in enumerate(fotos):
        A = zoals_model_ziet(pad, grootte)
        kaart, k, p, P0, beste = belangrijkheid(A, clip, m, apparaat)
        woorden, kader = trefwoorden(A, beste, clip, t_begrip, apparaat)
        items.append({"A": A, "kaart": kaart, "echt": echt, "P": P0, "woorden": woorden, "kader": kader})
        if (i + 1) % 10 == 0 or i + 1 == len(fotos):
            print(f"  {i + 1}/{len(fotos)}", flush=True)

    toon = items[:args.aantal] if args.gemiddeld else items
    figuur(toon, namen, klassen, map_ / "heatmap_europa.png", schaal=args.schaal)
    print(f"Figuur: {map_ / 'heatmap_europa.png'}")

    if args.gemiddeld:
        import matplotlib.pyplot as plt
        kaarten = []
        for it in items:
            h = np.clip(it["kaart"], 0, None)
            if h.sum() > 0:
                kaarten.append(h / h.sum())          # elke foto telt even zwaar
        gem = np.mean(kaarten, 0)
        drie = np.array_split(np.arange(RASTER), 3)
        delen = {f"{v} {h_}": float(gem[np.ix_(rr, cc)].sum())
                 for v, rr in zip(("boven", "midden", "onder"), drie)
                 for h_, cc in zip(("links", "midden", "rechts"), drie)}
        with open(map_ / "heatmap_gemiddeld.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["deel_van_beeld", "aandeel_belangrijkheid_%"])
            for k_, v in delen.items():
                w.writerow([k_, f"{100 * v:.1f}"])
        fig, assen = plt.subplots(1, 2, figsize=(9, 4.2), dpi=150)
        im = assen[0].imshow(vloeiend(gem, 240), cmap="Reds", vmin=0)
        assen[0].set_xticks([]); assen[0].set_yticks([])
        assen[0].set_title(f"Gemiddeld over {len(kaarten)} testfoto's", fontsize=11, loc="left")
        tabel = np.array([[delen[f"{v} {h_}"] for h_ in ("links", "midden", "rechts")]
                          for v in ("boven", "midden", "onder")]) * 100
        assen[1].imshow(tabel, cmap="Reds", vmin=0)
        for (a, b), v in np.ndenumerate(tabel):
            assen[1].text(b, a, f"{v:.0f}%", ha="center", va="center", fontsize=12,
                          color="white" if v > tabel.max() * 0.6 else "black")
        assen[1].set_xticks(range(3), ["links", "midden", "rechts"])
        assen[1].set_yticks(range(3), ["boven", "midden", "onder"])
        assen[1].set_title("Aandeel per deel van het beeld", fontsize=11, loc="left")
        fig.tight_layout(); fig.savefig(map_ / "heatmap_gemiddeld.png", bbox_inches="tight", facecolor="white")
        print(f"Gemiddelde: {map_ / 'heatmap_gemiddeld.png'}")
        maxen = np.array([it["kaart"].max() for it in items])
        print(f"  Grootste daling per foto: mediaan {np.median(maxen):.1f} procentpunt; "
              f"bij {100 * (maxen < 5).mean():.0f}% van de foto's minder dan 5 procentpunt")
        for k_, v in delen.items():
            print(f"  {k_:<16} {100 * v:5.1f}%")
        from collections import Counter
        duidelijk = [it for it in items if it["kaart"].max() >= MIN_DALING]
        print(f"  Bij {len(duidelijk)} van de {len(items)} foto's is één stuk duidelijk belangrijk (>= {MIN_DALING:g} procentpunt)")
        telling = Counter(it["woorden"][0] for it in duidelijk)
        with open(map_ / "heatmap_trefwoorden.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["trefwoord_op_belangrijkste_plek", "aantal_fotos", "procent"])
            for woord, aantal in telling.most_common():
                w.writerow([woord, aantal, f"{100 * aantal / max(len(duidelijk), 1):.1f}"])
        print("  Wat staat er het vaakst op de belangrijkste plek (van die foto's):")
        for woord, aantal in telling.most_common(10):
            print(f"    {woord:<24} {100 * aantal / max(len(duidelijk), 1):5.1f}%")
    if hasattr(os, "startfile"):
        os.startfile((map_ / ("heatmap_gemiddeld.png" if args.gemiddeld else "heatmap_europa.png")).resolve())


if __name__ == "__main__":
    main()
