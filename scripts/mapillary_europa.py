"""
Haalt een Europese dataset van Mapillary-foto's op: evenveel foto's per land.

Werkwijze:
  - Landsgrenzen uit Natural Earth (wordt de eerste keer gedownload).
  - Per land worden willekeurige punten gekozen; rond elk punt wordt in een
    vak van ca. 0,1 x 0,1 graad gezocht. Een foto telt alleen als hij echt in
    dat land ligt.
  - Max. 1 foto per opnamereeks en max. --max-per-maker foto's per maker, zodat
    het model veel verschillende camera's ziet.
  - Elke maker krijgt vast een "test" of "train" label (20% / 80% van de makers,
    op basis van de naam). Zo zit geen enkele maker in zowel training als test.

Gebruik (in de projectmap, met token.txt):
  python scripts/mapillary_europa.py                       # 150 foto's per land
  python scripts/mapillary_europa.py --per-land 250 --max-per-maker 10

Uitvoer: map data/europa/ met de foto's en data/europa/europa.csv.
Je kunt stoppen (Ctrl+C) en later verder gaan.
"""

import argparse
import csv
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

# Altijd vanuit de projectmap werken (de map boven scripts/), waar je het script ook start
import os as _os
_os.chdir(Path(__file__).resolve().parent.parent)

import requests

import mapillary_testset as mt

MAP = Path("data/europa")
CSV = MAP / "europa.csv"
LANDEN_BESTAND = Path("data/kaarten/europa_landen.geojson")
LANDEN_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
              "master/geojson/ne_50m_admin_0_countries.geojson")
UITSLUITEN = {"RU", "BY", "AX", "AD", "FO", "GG", "IM", "JE", "LI", "MC", "SM", "VA"}
EUROPA_VAK = (-25.0, 34.0, 45.0, 72.0)     # west, zuid, oost, noord (geen overzeese gebieden)
VAK = 0.10                                  # zoekvak in graden
PER_VAK = 2
WERKERS = 8
SEED = 7
KOLOMMEN = ["bestand", "image_id", "lat", "lon", "land", "land_naam", "datum",
            "sequence", "maker", "zoekpunt", "split"]


def split_van(maker):
    """Vaste toewijzing per maker: ca. 20% test, 80% train."""
    return "test" if int(hashlib.md5(maker.encode()).hexdigest(), 16) % 5 == 0 else "train"


def laad_landen():
    if not LANDEN_BESTAND.exists():
        print("Landsgrenzen downloaden (Natural Earth)...")
        r = requests.get(LANDEN_URL, timeout=120)
        r.raise_for_status()
        LANDEN_BESTAND.write_text(r.text, encoding="utf-8")
    data = json.loads(LANDEN_BESTAND.read_text(encoding="utf-8"))
    w0, z0, o0, n0 = EUROPA_VAK
    landen = []
    for f in data["features"]:
        p = f["properties"]
        code = p.get("ISO_A2_EH") or p.get("ISO_A2")
        if p["CONTINENT"] != "Europe" or code in UITSLUITEN:
            continue
        geo = f["geometry"]
        polys = geo["coordinates"] if geo["type"] == "MultiPolygon" else [geo["coordinates"]]
        delen = []
        for poly in polys:   # alleen delen binnen Europa (Frankrijk heeft overzeese gebieden)
            xs = [q[0] for q in poly[0]]; ys = [q[1] for q in poly[0]]
            rh = (min(xs), min(ys), max(xs), max(ys))
            if rh[0] >= w0 and rh[2] <= o0 and rh[1] >= z0 and rh[3] <= n0:
                delen.append((rh, poly))
        if not delen:
            continue
        landen.append({
            "code": code, "naam": p.get("NAME_NL") or p["ADMIN"], "delen": delen,
            "rechthoek": (min(d[0][0] for d in delen), min(d[0][1] for d in delen),
                          max(d[0][2] for d in delen), max(d[0][3] for d in delen)),
        })
    return landen


def in_land(lon, lat, land):
    w, z, o, n = land["rechthoek"]
    if not (w <= lon <= o and z <= lat <= n):
        return False
    for (pw, pz, po, pn), poly in land["delen"]:
        if pw <= lon <= po and pz <= lat <= pn:
            if mt.punt_in_ring(lon, lat, poly[0]) and not any(
                    mt.punt_in_ring(lon, lat, gat) for gat in poly[1:]):
                return True
    return False


def willekeurig_punt(land, rng):
    w, z, o, n = land["rechthoek"]
    for _ in range(10000):
        lon, lat = rng.uniform(w, o), rng.uniform(z, n)
        if in_land(lon, lat, land):
            return lat, lon
    raise RuntimeError(f"geen punt gevonden in {land['naam']}")


def zoek(token, lat, lon):
    """Zoekvraag; bij serverfout een kleiner vak (zoals mapillary_testset)."""
    for grootte in (VAK, VAK / 2, VAK / 4):
        h = grootte / 2
        bbox = f"{lon - h:.5f},{lat - h:.5f},{lon + h:.5f},{lat + h:.5f}"
        try:
            r = requests.get(mt.API_URL, params={"access_token": token, "fields": mt.VELDEN,
                                                 "bbox": bbox, "limit": 50}, timeout=30)
        except requests.RequestException:
            return []
        if r.status_code in (401, 403):
            sys.exit(f"Mapillary weigert de token ({r.status_code}). Controleer token.txt.")
        if r.status_code >= 500:
            continue
        return r.json().get("data", []) if r.status_code == 200 else []
    return []


def download(foto):
    try:
        r = requests.get(foto["thumb_1024_url"], timeout=60)
        r.raise_for_status()
        return foto, r.content
    except requests.RequestException:
        return foto, None


def main():
    ap = argparse.ArgumentParser(description="Europese dataset ophalen")
    ap.add_argument("--per-land", type=int, default=150)
    ap.add_argument("--max-per-maker", type=int, default=10)
    ap.add_argument("--extra", default="", help="landen die meer foto's krijgen, bijv. XK,BA,BG:900")
    ap.add_argument("--max-pogingen-per-land", type=int, default=0,
                    help="standaard 40 x --per-land")
    args = ap.parse_args()
    doel = {}
    if args.extra:
        codes, n = args.extra.split(":")
        doel = {c.strip(): int(n) for c in codes.split(",")}
    doel_van = lambda l: doel.get(l["code"], args.per_land)
    max_pog = args.max_pogingen_per_land or 40 * max([args.per_land] + list(doel.values()))

    token = mt.lees_token()
    landen = laad_landen()
    print(f"{len(landen)} landen: " + ", ".join(sorted(l["naam"] for l in landen)))
    MAP.mkdir(parents=True, exist_ok=True)

    ids, reeksen, per_maker = set(), set(), {}
    per_land = {l["code"]: 0 for l in landen}
    pogingen = {l["code"]: 0 for l in landen}
    nieuw = not CSV.exists()
    if not nieuw:
        for r in csv.DictReader(open(CSV, encoding="utf-8")):
            ids.add(r["image_id"]); reeksen.add(r["sequence"])
            per_maker[r["maker"]] = per_maker.get(r["maker"], 0) + 1
            per_land[r["land"]] = per_land.get(r["land"], 0) + 1
        print(f"{len(ids)} foto's al aanwezig, ga verder.")
    rng = random.Random(SEED + len(ids))
    pool = ThreadPoolExecutor(max_workers=WERKERS)

    def kies(fotos, land):
        rng.shuffle(fotos)
        gekozen = []
        for p in fotos:
            maker = (p.get("creator") or {}).get("username", "")
            reeks = p.get("sequence")
            if (p.get("is_pano") or not p.get("thumb_1024_url") or p["id"] in ids
                    or not reeks or reeks in reeksen
                    or per_maker.get(maker, 0) >= args.max_per_maker):
                continue
            lon, lat = p["geometry"]["coordinates"]
            if not in_land(lon, lat, land):
                continue
            p.update(_lat=lat, _lon=lon, _maker=maker, _land=land)
            ids.add(p["id"]); reeksen.add(reeks)
            per_maker[maker] = per_maker.get(maker, 0) + 1
            gekozen.append(p)
            if len(gekozen) >= PER_VAK:
                break
        return gekozen

    with open(CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KOLOMMEN)
        if nieuw:
            w.writeheader()
        try:
            while True:
                open_landen = [l for l in landen if per_land[l["code"]] < doel_van(l)
                               and pogingen[l["code"]] < max_pog]
                if not open_landen:
                    break
                # landen uit --extra worden 3x zo vaak gekozen
                kandidaten = open_landen + 2 * [l for l in open_landen if l["code"] in doel]
                ronde = [rng.choice(kandidaten) for _ in range(WERKERS)]
                punten = [willekeurig_punt(l, rng) for l in ronde]
                for l in ronde:
                    pogingen[l["code"]] += 1
                resultaten = list(pool.map(lambda pt: zoek(token, *pt), punten))
                te_doen = []
                for l, (plat, plon), fotos in zip(ronde, punten, resultaten):
                    for p in kies(fotos, l):
                        if per_land[l["code"]] + sum(q["_land"] is l for q in te_doen) < doel_van(l):
                            p["_zoekpunt"] = f"{plat:.4f},{plon:.4f}"
                            te_doen.append(p)
                for foto, inhoud in pool.map(download, te_doen):
                    if inhoud is None:
                        ids.discard(foto["id"]); per_maker[foto["_maker"]] -= 1
                        continue
                    naam = f"{foto['id']}.jpg"
                    (MAP / naam).write_bytes(inhoud)
                    datum = (datetime.fromtimestamp(foto["captured_at"] / 1000, tz=timezone.utc)
                             .date().isoformat() if foto.get("captured_at") else "")
                    land = foto["_land"]
                    w.writerow({"bestand": naam, "image_id": foto["id"],
                                "lat": f"{foto['_lat']:.6f}", "lon": f"{foto['_lon']:.6f}",
                                "land": land["code"], "land_naam": land["naam"], "datum": datum,
                                "sequence": foto["sequence"], "maker": foto["_maker"],
                                "zoekpunt": foto["_zoekpunt"], "split": split_van(foto["_maker"])})
                    per_land[land["code"]] += 1
                f.flush()
                totaal = sum(per_land.values())
                if totaal and totaal % 100 < len(te_doen):
                    klaar = sum(per_land[l["code"]] >= doel_van(l) for l in landen)
                    print(f"[{totaal}] foto's, {klaar}/{len(landen)} landen vol, "
                          f"{len(per_maker)} makers", flush=True)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    print("\nPer land:")
    for l in sorted(landen, key=lambda l: per_land[l["code"]]):
        vlag = "" if per_land[l["code"]] >= doel_van(l) else "  (minder: weinig Mapillary-dekking)"
        print(f"  {l['naam']:<24} {per_land[l['code']]:4d}{vlag}")
    print(f"\nKlaar: {sum(per_land.values())} foto's in '{MAP}/'.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nGestopt. Start opnieuw om verder te gaan.")
