# PWS Streetview AI

## Indeling

```
PWS/
├── LEESMIJ.md          dit bestand
├── requirements.txt    benodigde Python-pakketten
├── token.txt           Mapillary-token (NOOIT op GitHub zetten)
├── scripts/            alle Python-scripts
├── data/
│   ├── testset/        250 testfoto's + testset.csv (bevroren, niet aanpassen)
│   ├── trainset/       5000 trainingsfoto's (versie 1)
│   ├── embeddings/     vingerafdrukken (.npz) van de foto's
│   └── kaarten/        grenzen van provincies, gemeenten (en later Europa)
└── resultaten/
    ├── nulmeting/      bestaande modellen zonder training (GeoCLIP, StreetCLIP)
    ├── eigen_model/    eigen model op StreetCLIP-vingerafdrukken
    └── beste_model/    beste model + eerlijke test met onbekende makers
```

Alle commando's draai je vanuit de map PWS, met de .venv aan:
```
.venv\Scripts\activate
```

## Wat er al klaar is

| Script | Wat het doet | Resultaat in |
|---|---|---|
| `mapillary_testset.py` | testfoto's ophalen | `data/testset/` |
| `evalueer_modellen.py` | nulmeting GeoCLIP en StreetCLIP | `resultaten/nulmeting/` |
| `mapillary_trainset.py` | trainingsfoto's ophalen | `data/trainset/` |
| `train_eigen_model.py` | eigen model + leercurve | `resultaten/eigen_model/` |
| `train_beste_model.py` | beste model + eerlijke test | `resultaten/beste_model/` |

Die hoef je niet opnieuw te draaien.

## Nieuwe experimenten (optioneel)

### Alles in één keer ('s nachts)

```
python scripts/alles_draaien.py
```
Dit script doet A en B hieronder automatisch, en de laptop gaat ondertussen niet in slaapstand.
Laat de laptop aan de oplader staan, met het deksel open.
Wat er gebeurd is, staat in `logs/nacht.log`.

### Of stap voor stap

Elk script kun je stoppen met Ctrl+C en later opnieuw starten. Het gaat dan verder waar het was.

### A. Nederland met een betere trainset (veel makers, geen testmakers)

```
python scripts/mapillary_trainset.py --map data/trainset_v2 --aantal 8000 --max-per-maker 25 --zonder-testmakers
python scripts/maak_vingerafdrukken.py testset
python scripts/maak_vingerafdrukken.py trainset_v2
python scripts/train_beste_model.py --trainset trainset_v2
```
Resultaat: `resultaten/trainset_v2/`. Foto's ophalen en vingerafdrukken maken duurt elk een paar uur.

### B. Europa (land + plek)

```
python scripts/mapillary_europa.py
python scripts/maak_vingerafdrukken.py europa
python scripts/train_europa.py --zero-shot
```
Resultaat: `resultaten/europa/`.

### C. StreetCLIP fine-tunen (Google Colab, na stap A)

Uitleg staat bovenin `scripts/finetune_colab.py`.

### Tip

Het ophalen van A en B kan tegelijk, in twee terminals.
Het maken van de vingerafdrukken doe je daarna na elkaar.
