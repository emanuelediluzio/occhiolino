# 😉 Occhiolino

**Controllo qualità visivo generico, da adattare al proprio prodotto con poche foto.** Gli mostri i pezzi buoni e, se li hai, qualche difettoso: lui risponde **OK** o **NOK** e indica dove si trova il difetto.

Usa [DINOv3](https://ai.meta.com/dinov3/) di Meta e gira in locale: le foto non lasciano il computer.

**Paper:** metodo, test e risultati negativi sono descritti in inglese in [paper/main.pdf](paper/main.pdf).

![Esempi: in verde il difetto vero, in rosso la zona trovata dal modello](docs/esempi.jpg)

*Foto di test mai usate in addestramento. In verde il difetto segnato a mano, in rosso la zona trovata da Occhiolino.*

## Usalo sul tuo prodotto

Dopo l'[installazione](#installazione) si apre l'app, che gira nel browser ma resta sul tuo computer:

```bash
.venv/bin/python -m qc.app
```

1. **Prepara.** Crea un prodotto, trascina le foto dei pezzi buoni (almeno 15, meglio 75 o più) e, se le hai, dei difettosi (da 5 in su, meglio 20). Su ogni difettoso segna il difetto con un rettangolo.
2. **Crea modello.** Un pulsante; richiede circa 1 minuto, più 2-4 per la [pagella](#la-pagella), che stima quanti difettosi il modello perde.
3. **Controlla.** Trascina le foto nuove: per ognuna ricevi OK o NOK, con la zona sospetta in rosso. Se sbaglia, aggiungi la foto ai buoni o ai difettosi e ricrea il modello.

![Occhiolino con lo schermo di un telefono: foto, creazione del modello e pagella](docs/telefono.jpg)

*L'app su uno schermo largo come quello di un iPhone, simulato nel browser. L'app risponde solo dal computer su cui gira: dal telefono vero non è raggiungibile.*

![Scheda Controlla, verdetto OK e verdetto NOK in Safari su un iPhone 15 Pro simulato](docs/verdetto-iphone.jpg)

*La scheda "Controlla" in Safari, nel simulatore iOS di Xcode (iPhone 15 Pro, iOS 26.5). Due foto mai viste dal modello: una buona e una difettosa.*

Il test automatico è in `ios/`: apre l'app in Safari, sceglie le due foto dalla libreria e controlla che i verdetti siano giusti e visibili senza scorrere. Servono Xcode, [XcodeGen](https://github.com/yonaskolb/XcodeGen), l'app accesa con il prodotto di prova "Snack fritti" e le due foto aggiunte al simulatore con `xcrun simctl addmedia`, prima la buona e poi la difettosa:

```bash
cd ios && xcodegen && xcodebuild test -scheme UITests -destination "platform=iOS Simulator,name=NOME_DEL_SIMULATORE"
```

Accetta anche le foto HEIC dell'iPhone. Foto e modelli restano in `prodotti/`, che non finisce nel repo.

### Da terminale

Le stesse operazioni, con le foto in una cartella che contiene `buoni/` e, facoltativa, `difettosi/`:

```bash
.venv/bin/python -m qc.segna mio_prodotto                                   # segna i difetti nel browser
.venv/bin/python -m qc.inspect fit mio_prodotto                             # crea il modello
.venv/bin/python -m qc.pagella mio_prodotto                                 # stima quanti difettosi perde
.venv/bin/python -m qc.inspect run mio_prodotto foto.jpg --out risultati/   # controlla
```

```text
NOK punteggio   11.56 (soglia 2.96) 536 ms  .../009.JPG
OK  punteggio   -1.29 (soglia 2.96) 425 ms  .../099.JPG
```

![Pagina di qc.segna per segnare i difetti](docs/segna.jpg)

**Consigli per le foto**

- Stessa inquadratura e stesse proporzioni per tutte.
- Foto buone **varie**: giorni, luci e lotti diversi. In una prova con 45 foto consecutive ha poi scartato 4 pezzi buoni su 8, presi da un altro punto della serie.
- Più foto buone rendono la soglia più affidabile: un terzo serve a fissarla. Puntando al 5% di scarti, con 50 foto per la soglia si può arrivare per caso al 12%, con 300 a circa l'8%.
- Tieni da parte qualche foto, buona e difettosa, per verificare il risultato.

## La pagella

![Pagella di un prodotto di prova: difettosi persi, buoni scartati e consigli](docs/pagella.jpg)

Dopo ogni "Crea modello" Occhiolino si mette alla prova: a turno tiene da parte una parte delle foto, rifà il modello con le altre e giudica quelle escluse. Poi mostra le foto sbagliate e dice cosa aggiungere.

Verificata su 14 prodotti con 19-20 difettosi, confrontando la stima con il test su foto mai viste:

| Giudizio della pagella | Prodotti | Difettosi persi: stima | Difettosi persi: test |
|---|---|---|---|
| Buon punto di partenza | chiave, pastiglia, pillola, vite, pcb1 | 0% | 0-3% |
| Promettente, ma da confermare | pcb2, capsule, candele, maccheroni 2, snack | 5-15% | 3-15% |
| Non ancora affidabile | terminale, connettore, encoder, lama | 42-80% | 30-50% |

- **Difettosi persi: stima utile.** Ordina bene i prodotti (correlazione 0,95) e su quelli difficili è pessimista. In 13 casi su 14 il valore del test cade nell'intervallo indicato.
- **Buoni scartati: stima poco utile.** Viene sempre 5-8%, perché la soglia è scelta per scartarne circa il 5%. Nel test si va da 0% a 15%, e al 50% sulla lama. Si scopre solo provando foto buone di altri giorni.

I dati sono in `results/pagella.json` e si rifanno con `python -m qc.pagella_test` (circa 40 minuti su M1).

## Fine-tuning: come adattarlo

Ci sono tre livelli, dal più semplice al più impegnativo. Per quasi tutti basta il primo.

| Livello | Cosa si addestra | Cosa serve | Tempo su M1 |
|---|---|---|---|
| **1. Il tuo prodotto** | La testa difetti; DINOv3 resta congelato | Almeno 5 difettosi segnati, meglio 20 | circa 1 minuto |
| **2. Base generica** | La testa usata quando non ci sono difettosi | I 12 prodotti di VisA | circa 15 minuti |
| **3. DINOv3 stesso** | 73.728 parametri [LoRA](https://arxiv.org/abs/2106.09685) negli ultimi 6 blocchi | Più prodotti, ognuno con 15 buoni e 5 difettosi segnati | circa 5 minuti |

**Livello 1.** È il pulsante "Crea modello" dell'app, oppure:

```bash
.venv/bin/python -m qc.inspect fit mio_prodotto
```

**Livello 2.** Rifà `base/base.pt`:

```bash
.venv/bin/python -m qc.generic cache && .venv/bin/python -m qc.generic build
```

**Livello 3.** Rifinisce DINOv3 sui tuoi prodotti (senza `--products` usa VisA) e riscrive `base/lora.pt`:

```bash
.venv/bin/python -m qc.lora build --products prodotti/viti prodotti/tappi prodotti/molle
```

Poi crea il modello di un prodotto **nuovo** con la versione rifinita e confronta le due pagelle:

```bash
.venv/bin/python -m qc.inspect fit mio_prodotto --model dinov3-small+lora
.venv/bin/python -m qc.pagella mio_prodotto
.venv/bin/python -m qc.pagella mio_prodotto --model dinov3-small+lora
```

- Il confronto vale solo su un prodotto **non** usato nel fine-tuning: su quelli già visti la pagella è troppo ottimista.
- Dopo un nuovo `build` vanno ricreati i modelli fatti con `+lora`.
- L'app usa sempre DINOv3 congelato, perché il livello 3 non ha dimostrato vantaggi su prodotti di un altro dataset:

| Prova | Difettosi forniti | Congelato | Rifinito | Differenza (intervallo 95%) |
|---|---|---|---|---|
| VisA, famiglie escluse: AUROC | nessuno | 94,3 | **97,3** | +3,0 (da +0,6 a +6,3) |
| VisA, famiglie escluse: AUROC | 20 | 98,1 | 98,5 | +0,4 (da -0,1 a +1,0) |
| VIADUCT: AUROC | nessuno | 85,4 | 86,8 | +1,4 (da -1,3 a +3,6) |
| VIADUCT: difettosi persi | 19-20 | 19,7% | 21,7% | +2,0 (da -0,3 a +5,9) |
| VIADUCT: buoni scartati | 19-20 | 11,4% | 9,1% | -2,3 (da -5,5 a +1,0) |

Su VisA sono foto di validazione, su VIADUCT di test. Escludere alcuni prodotti dello stesso dataset faceva sembrare il fine-tuning molto più utile di quanto sia altrove.

## Come funziona

```mermaid
flowchart LR
    A[Foto] --> B[DINOv3-small<br/>congelato]
    B --> C[Memoria<br/>pezzi buoni]
    B --> D[Testa difetti]
    C -->|quanto è insolito| E[Somma dei punteggi]
    D -->|quanto somiglia a un difetto| E
    E --> F{Sopra soglia?}
    F -->|no| G[OK]
    F -->|sì| H[NOK + mappa del difetto]
```

- **Memoria:** confronta ogni zona della foto con i pezzi buoni già visti. Può segnalare anche difetti nuovi. Sulle foto intere guarda anche il solo ultimo strato di DINOv3, che coglie meglio la forma del pezzo.
- **Testa difetti:** una piccola rete che indica la posizione del difetto. Con meno di 5 difettosi segnati è quella **generica** (`base/base.pt`), addestrata su 12 prodotti. Da 5 in su è addestrata sul tuo prodotto.
- **Soglia:** scelta su foto buone tenute fuori dalla memoria, puntando a scartarne al massimo il 5%.

## Risultati

### Su VisA

![Difettosi non rilevati per prodotto, con 0, 5 e 20 foto difettose](docs/risultati.png)

Test su 12 prodotti, ciascuno con 150 pezzi buoni e 60 difettosi mai visti. Memoria di 50 foto buone, soglia su altre 50, un solo addestramento per prodotto.

| Foto difettose fornite | AUROC | Difettosi non rilevati | Buoni scartati |
|---|---|---|---|
| Nessuna | 96,7% | 15,4% | 7,1% |
| 5 | 98,3% | 8,7% | 6,8% |
| **20** | **98,6%** | **6,2%** | **6,2%** |

### Su prodotti nuovi: molto peggio

![Difettosi non rilevati sugli otto prodotti VIADUCT](docs/risultati-nuovi.png)

VisA è servito a fare tutte le scelte, quindi i suoi numeri sono ottimisti. Questa è la prova su 8 prodotti di un altro dataset, [VIADUCT](https://fordatis.fraunhofer.de/handle/fordatis/363) del Fraunhofer, scelti prima di vedere i risultati.

| Foto difettose fornite | AUROC | Difettosi non rilevati | Buoni scartati |
|---|---|---|---|
| Nessuna | 87,1% | 36,0% | 8,3% |
| 5 | 89,2% | 28,1% | 11,2% |
| 19-20 | 92,3% | 19,7% | 11,4% |

- Su vite, chiave, pillola e pastiglia, con 19-20 difettosi ne perde al massimo il 3%.
- Su terminale, connettore ed encoder ne perde il 30-37%. Sulla **lama da sega** è quasi a caso: i difetti sono minuscoli e le macchie naturali dei pezzi buoni gli somigliano.
- Qui le foto buone sono poche (40-145, più 15-70 per la soglia) e i pezzi girati in modi diversi. Per encoder e lama il test ha solo 10 difettosi, quindi quei numeri sono indicativi.

### Pezzi piccoli: ingrandirli uno a uno

![Maccheroni: a sinistra in verde il difetto vero, a destra in rosso la zona trovata](docs/maccheroni.jpg)

Sui maccheroni il difetto tipico è più piccolo di uno dei quadratini analizzati da DINOv3. Se le foto buone contengono sempre lo stesso numero di pezzi (da 2 a 12), piccoli e separati, Occhiolino li ritaglia e li ingrandisce da solo. In quel caso segnala come NOK anche una foto con un pezzo in meno o in più.

Difettosi non rilevati / buoni scartati, sul test:

| Prodotto | Foto difettose | Foto intera | Pezzi ingranditi |
|---|---|---|---|
| Maccheroni 1 | nessuna | 63% / 4% | **0% / 5%** |
| | 20 | 15% / 3% | **0% / 3%** |
| Maccheroni 2 | nessuna | 75% / 6% | **65% / 5%** |
| | 20 | 20% / 13% | **13% / 4%** |
| Candele | nessuna | 17% / 7% | **5% / 9%** |
| | 20 | 12% / 9% | 5% / 12% |

Non si attiva sulle capsule (numero variabile, spesso a contatto) né sui prodotti con un solo pezzo grande. Se si attiva, una foto richiede circa 0,7-0,9 secondi.

### Quanto serve la base generica

Per misurarla, ogni famiglia di prodotti è stata esclusa dall'addestramento della sua base: le quattro schede insieme, i due maccheroni insieme, i due snack insieme.

| Foto difettose | AUROC senza base → con base | Non rilevati senza → con | Buoni scartati senza → con |
|---|---|---|---|
| Nessuna | 93,0 → **93,7** | 24,2 → **22,6** | 6,1 → 6,9 |
| 5 | **96,2** → 95,9 | 16,2 → 14,9 | 6,4 → 8,1 |
| 20 | **97,8** → 97,4 | **8,6** → 11,1 | 6,8 → 7,1 |

Misure su foto intere, senza ingrandimento e senza il punteggio dell'ultimo strato. Il vantaggio è piccolo e viene soprattutto dai maccheroni, quindi la base si usa solo quando non ci sono abbastanza difettosi. A rendere il sistema generico è soprattutto DINOv3 con la memoria dei pezzi buoni.

### Cosa abbiamo provato dalla letteratura

| Prova | Esito |
|---|---|
| Ultimo strato di DINO al posto di tre, come [AnomalyDINO](https://arxiv.org/abs/2405.14529) | Capsule da 86,6 a 95,2 di AUROC, ma maccheroni 2 da 88,5 a 72,5: da solo scartato |
| **Tre strati + ultimo strato, sulle foto intere** | **Adottata.** Sui prodotti nuovi +1,5-2 punti di AUROC. Su VisA migliora con 0 e 5 difettosi, con 20 nessuna differenza |
| Rete che ricostruisce i pezzi buoni, come [Dinomaly](https://arxiv.org/abs/2405.14325) (versione ridotta, 2000 passi) | Circa 40 minuti per prodotto su M1. Su pcb2 pari alla memoria con il solo ultimo strato (94,2), sulle capsule +1: scartata |
| Risoluzione 1,5× e memoria senza limite di dimensione | Differenze sotto 1 punto sulla configurazione scelta: scartate |
| Sottospazi locali, come [LocalSubspaceAD](https://arxiv.org/abs/2611.32424) | Da soli peggio della memoria (92,3 contro 94,3). Sommati +0,65, ma quasi solo sui maccheroni, già risolti dall'ingrandimento: scartati |
| Fine-tuning di DINOv3 su molti prodotti (LoRA) | +3 punti su VisA, nessun vantaggio dimostrato su VIADUCT: resta un'[opzione](#fine-tuning-come-adattarlo) |
| Pezzi uguali nella stessa foto come riferimento l'uno dell'altro, con 1-4 foto buone, combinati con [LoupeAD](https://arxiv.org/abs/2612.35470) | Su VisA a 4 foto da 96,4 a 97,2 di AUROC. Su [MVTec AD 2](docs/verifica-ad2.md), con regole fissate prima, **non confermato**: la media sale ma il riso perde 6,5 punti e i pezzi vicini in sé non aiutano. Non è nell'app |
| Pezzi rigidi: allineare la foto al riferimento e confrontare solo la stessa posizione, combinato con LoupeAD | Sulle 4 schede di VisA a 4 foto da 95,6 a 97,4 di AUROC. Su [Real-IAD](docs/verifica-realiad.md), con regole pubblicate prima, **non confermato**: scende da 94,8 a 93,2. Su [MVTec AD](docs/verifica-mvtec.md) la regola non si attiva. Non è nell'app |
| Foto ruotate o specchiate nella memoria | Nessun guadagno: scartata |
| Ingrandire anche il pezzo singolo | Nessun guadagno: scartata |

Scelte fatte su foto di sviluppo, mai sul test. Le rotazioni e il pezzo singolo sono stati provati sugli 8 prodotti VIADUCT dopo la conferma.

### Limiti

- È un prototipo, **non è pronto per la produzione**. Su un prodotto nuovo i risultati vanno sempre misurati: possono essere molto peggiori di quelli su VisA.
- I casi più difficili restano i maccheroni 2 (disposti in modo casuale: senza foto difettose ne perde il 65%, con 20 il 13%), le capsule e la scheda pcb2.
- Sulle candele scarta troppi pezzi buoni: dal 9% al 18%.
- L'ingrandimento richiede sfondo uniforme e pezzi che non si toccano. Un frammento molto piccolo può essere ignorato.
- Con 60 difettosi per prodotto, differenze di pochi punti non sono significative.
- La scelta di usare la base solo senza difettosi è stata presa guardando questo test, che per quattro prodotti era già servito a confrontare versioni precedenti. Prima di un uso reale va rifatto su foto nuove.

Su un Mac M1 una foto richiede circa 0,3-0,5 secondi.

### DINOv2 o DINOv3

Prove su quattro prodotti con 20 difettosi, media di 3 addestramenti.

![DINOv2, DINOv3 e foto specchiate a confronto](docs/confronto-modelli.png)

### Cosa abbiamo provato sulle capsule

AUROC sulle foto di validazione, media di 3 addestramenti dove non indicato.

| Prova | AUROC | Esito |
|---|---|---|
| Versione di partenza | 94,2 | |
| Risoluzione 1,3× | 94,4 | nessuna differenza |
| Risoluzione 1,7× | 91,8 | peggiora |
| Risoluzione 2×, a riquadri | 87,7 | peggiora |
| **Foto specchiate** | **98,6** | **adottata** |
| Foto specchiate + ultimi 2 strati di DINOv3 riaddestrati (2 addestramenti) | 98,2 (97,9 senza riaddestrarli) | guadagno minimo, scartata |

È stato scartato anche il ritaglio delle singole capsule in base al colore: fondeva quelle vicine e ne spezzava altre.

## Installazione

Serve Python 3.12 e, per DINOv3, l'accesso approvato [su Hugging Face](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/hf auth login
.venv/bin/hf download facebook/dinov3-vits16-pretrain-lvd1689m --local-dir models/dinov3-small
```

Per usarlo sulle tue foto basta questo. Il dataset serve solo per rifare le misure (1,9 GB):

```bash
mkdir -p data/visa
curl -L https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar | tar -xf - -C data/visa
```

Per la prova sui prodotti nuovi, scarica da [VIADUCT](https://fordatis.fraunhofer.de/handle/fordatis/363) i file 05, 08, 12, 28, 35, 38, 39 e 48 ed estraili in `data/viaduct` (circa 470 MB).

## Rifare le misure

```bash
.venv/bin/python -m qc.generic cache       # prepara i 12 prodotti (circa 15 minuti, 5 GB di cache)
.venv/bin/python -m qc.generic test        # test con famiglie escluse (circa 30 minuti)
.venv/bin/python -m qc.generic build       # ricrea base/base.pt
.venv/bin/python -m qc.zoom_test macaroni1 macaroni2 candle   # pezzi ingranditi (circa 20 minuti)
.venv/bin/python -m qc.confirm             # 8 prodotti VIADUCT (circa 20 minuti)
.venv/bin/python -m qc.lora dev            # fine-tuning su metà famiglie, giudizio sulle altre (circa 20 minuti)
.venv/bin/python -m qc.lora build          # ricrea base/lora.pt (circa 5 minuti)
.venv/bin/python -m qc.lora_test viaduct   # congelato contro rifinito (circa 55 minuti)
.venv/bin/python -m qc.subspace            # sottospazi locali (circa 5 minuti)
.venv/bin/python -m qc.train --test        # quattro prodotti, 3 addestramenti (circa 10 minuti)
.venv/bin/python -m qc.features            # confronto DINOv2/DINOv3: estrae le feature (circa 5 GB)
.venv/bin/python -m qc.evaluate            # poi misura; --model dinov2-small a entrambi per DINOv2
```

## Struttura

| File | Cosa fa |
|---|---|
| `qc/app.py`, `qc/app.html` | App nel browser: prepara, crea il modello, controlla |
| `qc/data.py` | Divide le foto in addestramento, validazione e test |
| `qc/features.py` | Estrae le feature DINO |
| `qc/models.py` | Memoria dei pezzi buoni e testa difetti |
| `qc/generic.py` | Base generica: addestramento e test con famiglie escluse |
| `qc/pieces.py` | Trova e ingrandisce i pezzi separati |
| `qc/zoom_test.py` | Test dell'ingrandimento |
| `qc/segna.py` | Pagina per segnare i difetti sulle proprie foto |
| `qc/train.py` | Addestra la testa di un prodotto |
| `qc/evaluate.py` | Confronta DINOv2 e DINOv3 |
| `qc/confirm.py` | Prova sui prodotti nuovi (VIADUCT) |
| `qc/memory_test.py`, `qc/memory_all.py` | Esperimenti: strati e punteggi della memoria |
| `qc/resolution.py` | Esperimento: risoluzioni diverse |
| `qc/finetune.py` | Esperimento: riaddestrare gli ultimi strati di DINOv3 |
| `qc/lora.py`, `qc/lora_test.py` | Fine-tuning di DINOv3 su molti prodotti e suo test |
| `qc/subspace.py` | Esperimento: sottospazi locali |
| `qc/peers.py`, `qc/multi.py` | Esperimento: pezzi uguali nella stessa foto come riferimento |
| `qc/aligned.py`, `qc/rigid_report.py` | Esperimento: confronto per posizione sui pezzi rigidi |
| `paper/` | Paper in LaTeX; `make_assets.py` genera tabelle e figure da `results/` |
| `qc/inspect.py` | Crea il modello finale e ispeziona foto |
| `qc/sheet.py` | Genera il foglio di esempi |

## Licenze e crediti

- **Codice:** [MIT](LICENSE), © Emanuele Di Luzio. Non copre i pesi in `base/` né le immagini derivate dai dataset, che seguono le licenze qui sotto.
- **Foto:** dataset [VisA](https://github.com/amazon-science/spot-diff) di Amazon, CC BY 4.0. Le immagini in `docs/` ne derivano, con maschere ed evidenziazioni aggiunte. Zou et al., *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*, ECCV 2022.
- **VIADUCT:** Fraunhofer, CC BY 4.0. Usato solo per le misure; le foto non sono in questo repo.
- **DINOv3:** [licenza Meta](https://ai.meta.com/resources/models-and-libraries/dinov3-license). I pesi di DINOv3 non sono in questo repo. `base/base.pt` è una testa addestrata sulle sue feature e `base/lora.pt` ne modifica gli ultimi strati, perciò sono accompagnati da una [copia della licenza](base/LICENSE-DINOv3.md). Sono anche su [Hugging Face](https://huggingface.co/emanuelediluzio/occhiolino).
- **DINOv2:** Apache 2.0.
- **LoupeAD:** MIT. Le estrazioni delle foto di riferimento in `benchmarks/` vengono dal [suo repository](https://github.com/kaigeliang/LoupeAD), con una [copia della licenza](benchmarks/LICENSE-LoupeAD). Il suo codice non è in questo repo.
- **MVTec AD, MVTec AD 2 e Real-IAD:** CC BY-NC-SA 4.0, solo per usi non commerciali. Usati per le misure; le foto non sono in questo repo.
