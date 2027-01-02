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
