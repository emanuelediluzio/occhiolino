# Verifica del confronto per posizione su Real-IAD: regole scritte prima dei risultati

Scritte il 2 gennaio 2027. In questo progetto Real-IAD non è mai stato usato. Finora sono state scaricate solo le 12 foto buone
di riferimento di ogni prodotto, per vedere dove si attiva la regola. Nessuna foto di test è stata scaricata.

**Domanda.** Sui pezzi rigidi il confronto per posizione migliora LoupeAD anche su prodotti mai usati per costruire il metodo?
La verifica su MVTec AD non aveva risposto, perché lì la regola non si attiva.

**Metodo.** `qc/aligned.py`, lo stesso fissato in `docs/verifica-mvtec.md`, senza cambiamenti: DINOv3-B, blocco 10, raggio 4,
1% di patch peggiori, regola con soglia 50, punteggio radice(allineato × LoupeAD). La regola dei pezzi vicini non si usa: su
MVTec AD 2 non è stata confermata.

**Prodotti.** Con 4 foto la regola si attiva in tutte e tre le estrazioni su pcb, phone_battery, sim_card_set, switch, toy, usb e
usb_adaptor, e in una su tre su audiojack. Sugli altri 22 il sistema coincide con LoupeAD e la differenza è zero per costruzione:
non si calcolano, e la media sui 30 prodotti non si riporta.

**Protocollo.** Vista dall'alto (C1), divisione ufficiale `realiad_jsons_sv`, foto a 1024 pixel, AUROC per foto. Riferimenti:
3 estrazioni da 1 e 4 foto fra le buone di addestramento, escluse le prime 20, che servono per la soglia
(`fewshot.draws`). LoupeAD con il codice degli autori sulle stesse foto.

**Misura principale.** AUROC con 4 foto buone, media delle 3 estrazioni, sugli 8 prodotti. Positivo se la media supera LoupeAD e
nessun prodotto perde più di 2 punti. Secondarie: 1 foto; difettosi persi e buoni scartati alla soglia del 95%.
Si riportano tutti i numeri, anche negativi. Si esegue una volta sola; dopo, il metodo non si cambia usando questi risultati.

## Esito (2 gennaio 2027): criterio non raggiunto

Eseguita una volta sola, con il metodo scritto sopra. Con 4 foto buone la media **scende** da 94,8 a 93,2, in tutte e tre le
estrazioni, e due prodotti perdono più di 2 punti (switch e toy). Con 1 foto scende da 92,1 a 91,1.

| Prodotto (4 foto) | AUROC LoupeAD | AUROC solo posizione | AUROC insieme | Persi LoupeAD | Persi insieme | Scartati LoupeAD | Scartati insieme |
|---|---|---|---|---|---|---|---|
| audiojack | 92,3 | 91,9 | 92,1 | 55,1 | 55,1 | 0,5 | 0,5 |
| pcb | 94,0 | 91,5 | 93,7 | 30,8 | 27,5 | 3,5 | 6,1 |
| phone_battery | 97,2 | 94,6 | 96,8 | 22,0 | 15,3 | 1,6 | 3,9 |
| sim_card_set | 98,8 | 94,9 | 98,1 | 5,5 | 5,5 | 6,2 | 11,9 |
| switch | 96,4 | 65,0 | 88,9 | 14,7 | 24,9 | 5,5 | 16,2 |
| toy | 91,3 | 83,8 | 88,7 | 49,9 | 47,6 | 1,1 | 3,1 |
| usb | 96,5 | 88,9 | 95,1 | 16,1 | 22,3 | 4,9 | 5,6 |
| usb_adaptor | 92,1 | 90,1 | 92,2 | 33,7 | 42,5 | 5,4 | 3,7 |
| **Media degli 8** | **94,8** | **87,6** | **93,2** | **28,5** | **30,1** | **3,6** | **6,4** |

Persi e scartati sono in percentuale, alla soglia del 95%. Tutti i numeri sono in `results/rigid_realiad.json`.

**Perché, guardando le foto dopo.** L'allineamento riesce quasi sempre. Su sfondo bianco, però, il ritaglio tiene solo una parte
del pezzo: dell'interruttore resta il pulsante rosso e si perde il corpo nero. È un difetto del nostro metodo, ma non spiega
tutto: senza switch la media scende comunque da 94,6 a 93,8, e phone_battery e toy, ritagliati bene, non migliorano.

**Conclusione.** Il guadagno visto sulle schede di VisA non si conferma. Il confronto per posizione non entra nell'app.
