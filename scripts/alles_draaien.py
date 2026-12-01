"""
Draait alle nieuwe experimenten achter elkaar, zodat je het 's nachts kunt
laten lopen.

    python scripts/alles_draaien.py
    python scripts/alles_draaien.py --alleen nl       (of: --alleen europa)

Wat er gebeurt:
  - Nederland en Europa lopen als twee sporen naast elkaar.
  - Downloaden gebeurt tegelijk. Vingerafdrukken maken en trainen kosten veel
    rekenkracht en gebeuren daarom om de beurt.
  - Mislukt een stap (bijv. internet even weg), dan wordt hij tot 3 keer
    opnieuw gestart. De scripts gaan dan verder waar ze waren.
  - Downloaden stopt op een vaste tijd (standaard Nederland 07:00, Europa 05:00).
    Daarna gaat het script verder met de foto's die er dan zijn, zodat er
    's ochtends resultaten zijn. Aanpassen: --nl-tot 06:30 --europa-tot 04:00
  - Zolang het loopt, gaat Windows niet in slaapstand. Laat de laptop wel aan
    de oplader staan en het deksel open.

Alles wat de scripts printen komt in logs/ (één bestand per stap). Het overzicht
staat in logs/nacht.log. Je kunt het venster tussendoor gewoon bekijken.
"""

import argparse
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import os
os.chdir(Path(__file__).resolve().parent.parent)

PY = sys.executable
S = "scripts/"
SPOREN = {
    "nl": [
        ("nl_downloaden", [PY, S + "mapillary_trainset.py", "--map", "data/trainset_v2", "--aantal", "8000",
                           "--max-per-maker", "25", "--zonder-testmakers"], "data/trainset_v2/trainset_v2.csv"),
        ("nl_vingerafdrukken_test", [PY, S + "maak_vingerafdrukken.py", "testset"], None),
        ("nl_vingerafdrukken_train", [PY, S + "maak_vingerafdrukken.py", "trainset_v2"], None),
        ("nl_trainen", [PY, S + "train_beste_model.py", "--trainset", "trainset_v2", "--uit", "resultaten/trainset_v2"], None),
    ],
    "europa": [
        ("europa_downloaden", [PY, S + "mapillary_europa.py", "--per-land", "150"], "data/europa/europa.csv"),
        ("europa_vingerafdrukken", [PY, S + "maak_vingerafdrukken.py", "europa"], None),
        ("europa_trainen", [PY, S + "train_europa.py", "--zero-shot", "--uit", "resultaten/europa"], None),
    ],
}
POGINGEN = 3
LOGS = Path("logs")
EINDTIJD = {}
rekenslot = threading.Lock()
stoppen = threading.Event()
lopend = set()
logslot = threading.Lock()
uitkomst = {}


def log(tekst):
    regel = f"[{datetime.now():%H:%M:%S}] {tekst}"
    with logslot:
        print(regel, flush=True)
        with open(LOGS / "nacht.log", "a", encoding="utf-8") as f:
            f.write(regel + "\n")


def csv_opschonen(pad):
    """Na een gedwongen stop: halve regels en regels zonder foto weghalen."""
    import csv
    pad = Path(pad)
    with open(pad, newline="", encoding="utf-8") as f:
        lezer = csv.DictReader(f)
        kolommen, rijen = lezer.fieldnames, list(lezer)
    goed = []
    for r in rijen:
        try:
            float(r["lat"]); float(r["lon"])
        except (TypeError, ValueError, KeyError):
            continue
        if None not in r.values() and (pad.parent / r["bestand"]).exists():
            goed.append(r)
    tmp = pad.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolommen)
        w.writeheader(); w.writerows(goed)
    os.replace(tmp, pad)
    return len(goed)


def stap(naam, cmd, csvpad=None, eind=None):
    for poging in range(1, POGINGEN + 1):
        start = time.time()
        log(f"START {naam}" + (f" (poging {poging})" if poging > 1 else ""))
        with open(LOGS / f"{naam}.log", "a", encoding="utf-8") as f:
            f.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} poging {poging} =====\n")
            f.flush()
            proces = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                                      env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
            lopend.add(proces)
            while proces.poll() is None:
                if eind and time.time() > eind:
                    proces.terminate(); proces.wait()
                    n = csv_opschonen(csvpad)
                    log(f"TIJD  {naam}: eindtijd {datetime.fromtimestamp(eind):%H:%M} bereikt, verder met {n} foto's")
                    return True
                time.sleep(5)
            code = proces.returncode
            lopend.discard(proces)
        if stoppen.is_set():
            return False
        minuten = (time.time() - start) / 60
        if code == 0:
            log(f"KLAAR {naam} ({minuten:.0f} min)")
            return True
        log(f"FOUT  {naam} (code {code}, na {minuten:.0f} min) - zie logs/{naam}.log")
        time.sleep(60)
    return False


def spoor(naam, stappen):
    for stapnaam, cmd, csvpad in stappen:
        if stoppen.is_set():
            return
        if csvpad:          # downloaden: tegelijk, met tijdslimiet
            gelukt = stap(stapnaam, cmd, csvpad, EINDTIJD.get(naam))
        else:               # rekenwerk: om de beurt
            with rekenslot:
                gelukt = stap(stapnaam, cmd)
        uitkomst[stapnaam] = "klaar" if gelukt else "mislukt"
        if not gelukt:
            log(f"Spoor '{naam}' gestopt: {stapnaam} lukte niet.")
            return


def wakker_houden(aan):
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if aan else 0))


def main():
    ap = argparse.ArgumentParser(description="Alle nieuwe experimenten achter elkaar")
    ap.add_argument("--alleen", choices=list(SPOREN))
    ap.add_argument("--europa-per-land", type=int, default=150)
    ap.add_argument("--europa-extra", default="", help="bijv. XK,BA,BG:900 (meer foto's voor moeilijke landen)")
    ap.add_argument("--ronde", default="", help="bijv. 2: resultaten in resultaten/europa_ronde2 enz.")
    ap.add_argument("--nl-tot", default="07:00", help="tijd waarop het downloaden voor NL stopt")
    ap.add_argument("--europa-tot", default="05:00", help="tijd waarop het downloaden voor Europa stopt")
    args = ap.parse_args()
    for spoornaam, tijd in (("nl", args.nl_tot), ("europa", args.europa_tot)):
        u, m = map(int, tijd.split(":"))
        eind = datetime.now().replace(hour=u, minute=m, second=0, microsecond=0)
        if eind <= datetime.now():
            eind += timedelta(days=1)
        EINDTIJD[spoornaam] = eind.timestamp()
    LOGS.mkdir(exist_ok=True)
    if not Path("token.txt").exists():
        sys.exit("token.txt niet gevonden in de projectmap.")
    if not Path("data/testset/testset.csv").exists():
        sys.exit("data/testset/testset.csv niet gevonden. Draai eerst: python orden_map.py")
    sporen = {args.alleen: SPOREN[args.alleen]} if args.alleen else SPOREN
    staart = f"_ronde{args.ronde}" if args.ronde else ""
    for stappen in SPOREN.values():
        for _, cmd, _ in stappen:
            if "--per-land" in cmd:
                cmd[cmd.index("--per-land") + 1] = str(args.europa_per_land)
                if args.europa_extra:
                    cmd += ["--extra", args.europa_extra]
            if "--uit" in cmd:
                cmd[cmd.index("--uit") + 1] += staart
    begin = time.time()
    wakker_houden(True)
    log("Begonnen: " + ", ".join(f"{n} (downloaden tot {datetime.fromtimestamp(EINDTIJD[n]):%H:%M})"
                                   for n in sporen))
    try:
        draden = [threading.Thread(target=spoor, args=(n, s)) for n, s in sporen.items()]
        for d in draden:
            d.start()
        while any(d.is_alive() for d in draden):
            for d in draden:
                d.join(1)
    except KeyboardInterrupt:
        stoppen.set()
        for pr in list(lopend):
            pr.terminate()
        log("Gestopt met Ctrl+C. Start opnieuw om verder te gaan (downloads gaan verder waar ze waren).")
        return
    finally:
        wakker_houden(False)
    log(f"Alles afgelopen na {(time.time() - begin) / 3600:.1f} uur.")
    for n, s in sporen.items():
        for stapnaam, _, _ in s:
            log(f"  {stapnaam:<26} {uitkomst.get(stapnaam, 'niet gedaan')}")


if __name__ == "__main__":
    main()
