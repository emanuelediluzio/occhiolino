# Verifica su MVTec AD 2: regole scritte prima dei risultati

Scritte il 31 dicembre 2026. Fino a questo momento di MVTec AD 2 sono state viste solo 18 foto buone di
addestramento (noci, tasselli, riso), per controllare se la regola che trova i pezzi si attiva.

**Domanda.** Quando in una foto ci sono più pezzi uguali, usare gli altri pezzi della stessa foto come
riferimento aiuta anche su prodotti mai usati per costruire il metodo?

**Metodo.** `qc/multi.py` così com'è nel commit che contiene questo file, salvo correzioni che la prova su VisA
renda necessarie: in quel caso si aggiorna questo file prima di lanciare la verifica.

**Aggiornamento prima del lancio (1 gennaio 2027).** Le prove su VisA hanno fissato il punteggio finale:
media geometrica fra pezzi vicini e LoupeAD, radice(pezzi × LoupeAD). Scelta sulla metà di sviluppo di VisA,
confermata sull'altra metà. Su MVTec AD 2 i pezzi si toccano, quindi si usa la versione a finestre. Corretto
anche un errore di memoria esaurita, che non cambia i punteggi. Nessuna foto di test di MVTec AD 2 è stata vista.

**Prodotti.** Tutti gli 8 di MVTec AD 2. Dove la regola non si attiva sulle foto di riferimento, il sistema
coincide con LoupeAD e la differenza è zero per costruzione. Ci aspettiamo che si attivi su noci, tasselli e riso.

**Protocollo.** 4 foto buone di riferimento, 3 estrazioni (`fewshot.draws`), prese da `train/good` escluse le
prime 20, che servono per la soglia. Test: `test_public`, tutte le luci. Stesse foto per i due metodi.

**Confronto.** LoupeAD (commit 07a9064) rieseguito da noi con le sue funzioni.

Si usa direttamente la loro classe `LoupeADDetector`, con le impostazioni del loro benchmark (`qc/loupe_original.py`).

**Misura principale.** AUROC per foto del punteggio finale, media delle 3 estrazioni, sui prodotti dove la regola si attiva.
Il risultato è positivo se la media supera LoupeAD e nessuno dei prodotti perde più di 2 punti.
Si riportano comunque tutti i numeri, anche quelli negativi, e la versione senza vicini.

**Una volta sola.** Dopo la verifica il metodo non si cambia usando questi risultati.
