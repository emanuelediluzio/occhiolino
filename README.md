# 😉 Occhiolino

**Controllo qualità visivo che impara da poche foto.** Gli mostri 50 pezzi buoni e 20 difettosi, lui risponde **OK** o **NOK** e indica dove si trova il difetto.

Usa [DINOv3](https://ai.meta.com/dinov3/) di Meta e gira in locale: le foto non lasciano il computer.

![Esempi: in verde il difetto vero, in rosso la zona trovata dal modello](docs/esempi.jpg)

*Foto di test mai usate in addestramento. In verde il difetto segnato a mano, in rosso la zona trovata da Occhiolino.*

## Come funziona

```mermaid
flowchart LR
    A[Foto] --> B[DINOv3-small<br/>congelato]
    B --> C[Memoria<br/>50 pezzi buoni]
    B --> D[Testa difetti<br/>20 pezzi difettosi]
    C -->|quanto è insolito| E[Somma dei punteggi]
    D -->|quanto somiglia a un difetto| E
    E --> F{Sopra soglia?}
    F -->|no| G[OK]
    F -->|sì| H[NOK + mappa del difetto]
```

- **Memoria:** confronta ogni zona della foto con i pezzi buoni già visti. Può segnalare anche difetti nuovi.
- **Testa difetti:** una piccola rete addestrata sulle foto difettose. Indica la posizione del difetto.
- **Soglia:** scelta su foto separate, puntando a scartare al massimo il 5% dei pezzi buoni.

## Risultati

![Difettosi non rilevati e buoni scartati, DINOv2 e DINOv3 a confronto](docs/risultati.png)

Per ogni prodotto il test contiene 150 pezzi buoni e 60 difettosi. I valori sono la media di 3 addestramenti.

| Prodotto | AUROC | Difettosi non rilevati | Buoni scartati |
|---|---|---|---|
| Scheda pcb3 | 98,7% | 6,1% | 2,4% |
| Scheda pcb1 | 98,0% | 5,6% | 9,6% |
| Anacardi | 97,7% | 7,2% | 8,4% |
| Capsule | 94,1% | 19,4% | 7,8% |

Su un Mac M1 una foto richiede circa 0,3-0,4 secondi.

### Limiti

- È un prototipo, **non è pronto per la produzione**.
- Con 60 difettosi per prodotto, differenze di pochi punti non sono significative.
- Le capsule sono il caso più difficile: una ventina di pezzi per foto e difetti molto piccoli.
- Con sole 5 foto difettose la testa è poco affidabile.
<!-- RISOLUZIONE -->

## Installazione

Serve Python 3.12 e, per DINOv3, l'accesso approvato [su Hugging Face](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/hf auth login
.venv/bin/hf download facebook/dinov3-vits16-pretrain-lvd1689m --local-dir models/dinov3-small
```

Dataset (1,9 GB da scaricare, circa 780 MB su disco per i quattro prodotti):

```bash
mkdir -p data/visa
curl -L https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar | tar -xf - -C data/visa --include='*pcb1/*' --include='*pcb3/*' --include='*cashew/*' --include='*capsules/*'
```

`--include` funziona con il `tar` di macOS. Su Linux usa `--wildcards` seguito dai quattro percorsi.

## Uso

```bash
.venv/bin/python -m qc.features            # estrae le feature, una volta sola (circa 5 GB di cache)
.venv/bin/python -m qc.evaluate            # misura sul test
.venv/bin/python -m qc.inspect fit cashew  # crea il modello finale di un prodotto
.venv/bin/python -m qc.inspect run cashew foto.jpg --out results/demo
```

Per ogni foto stampa verdetto, punteggio e tempo, e salva l'immagine con la zona sospetta:

```text
NOK punteggio    9.73 (soglia 2.90) 398 ms  .../cashew/Data/Images/Anomaly/009.JPG
OK  punteggio   -1.59 (soglia 2.90) 402 ms  .../cashew/Data/Images/Normal/099.JPG
```

## Struttura

| File | Cosa fa |
|---|---|
| `qc/data.py` | Divide le foto in addestramento, validazione e test |
| `qc/features.py` | Estrae le feature DINO |
| `qc/models.py` | Memoria dei pezzi buoni e testa difetti |
| `qc/evaluate.py` | Misura i risultati sul test |
| `qc/resolution.py` | Confronta risoluzioni diverse |
| `qc/inspect.py` | Crea il modello finale e ispeziona foto |
| `qc/sheet.py` | Genera il foglio di esempi |

## Licenze e crediti

- **Foto:** dataset [VisA](https://github.com/amazon-science/spot-diff) di Amazon, CC BY 4.0. Le immagini in `docs/` ne derivano, con maschere ed evidenziazioni aggiunte. Zou et al., *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*, ECCV 2022.
- **DINOv3:** [licenza Meta](https://ai.meta.com/resources/models-and-libraries/dinov3-license). I pesi non sono in questo repo. Chi li distribuisce, anche derivati, deve allegare la licenza.
- **DINOv2:** Apache 2.0.
