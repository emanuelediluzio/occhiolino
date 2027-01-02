# Verifica del confronto per posizione su MVTec AD: regole scritte prima dei risultati

Scritte il 2 gennaio 2027. In questo progetto MVTec AD non è mai stato usato né aperto.

**Domanda.** Sui pezzi rigidi, raddrizzare la foto sul riferimento e confrontare ogni zona solo con le zone vicine alla
stessa posizione migliora LoupeAD anche su prodotti mai usati per costruire il metodo?

**Metodo** (`qc/aligned.py`), scelto su metà delle foto di test delle quattro schede di VisA e confermato sull'altra metà:
DINOv3-B, blocco 10, lato lungo 1280 pixel, raggio di 4 patch, media dell'1% di patch peggiori, punteggio finale
radice(allineato × LoupeAD). Se una foto non si allinea vale LoupeAD, riportato alla stessa scala con le foto di calibrazione.

**Quando si attiva.** Mediana delle corrispondenze coerenti fra le coppie di riferimenti almeno 50. Con un solo
riferimento si usano le 20 foto buone di calibrazione, che il protocollo prevede già per la soglia.
La soglia 50 è scelta guardando i riferimenti di VisA: schede almeno 63 per ogni coppia, altri prodotti mediana al massimo 24.

**Sistema completo.** Pezzo rigido: allineato × LoupeAD. Altrimenti, se la regola dei pezzi si attiva (solo con 4 foto):
pezzi vicini × LoupeAD. Altrimenti LoupeAD. Se si attivano entrambe vince la regola del pezzo rigido.

**Protocollo.** 15 prodotti, test ufficiale, estrazioni pubblicate da LoupeAD con 1, 2 e 4 foto, 3 estrazioni. LoupeAD
rieseguito con il codice degli autori sulle stesse foto.

**Misura principale.** AUROC per foto con 4 foto buone, media delle 3 estrazioni, sui prodotti dove si attiva la regola del
pezzo rigido. Positivo se la media supera LoupeAD e nessun prodotto perde più di 2 punti.
Secondarie: 1 e 2 foto, media sui 15 prodotti. Si riportano tutti i numeri, anche negativi. Si esegue una volta sola e dopo
il metodo non si cambia usando questi risultati.

## Esito (2 gennaio 2027): non conclusivo

Con 4 foto la regola del pezzo rigido **non si attiva su nessuno dei 15 prodotti**, quindi la misura principale non si può
calcolare: MVTec AD non conferma e non smentisce il confronto per posizione. Mediana delle corrispondenze quasi sempre sotto
15, contro almeno 83 sulle schede di VisA. L'unica attivazione è un falso allarme su leather con 2 foto, senza effetto (100,0
per entrambi).

- LoupeAD rieseguito, media dei 15 prodotti: 96,5 con 1 foto, 97,1 con 2, 98,4 con 4.
- La regola dei pezzi si attiva su grid (2 estrazioni su 3) e tile (3 su 3): 100,0 per entrambi i metodi.
- Calcolo incompleto: su transistor la regola dei pezzi si è attivata con finestre minuscole e la memoria della GPU è finita;
  transistor, wood e zipper non hanno quindi il punteggio dei pezzi. La media del sistema completo non si riporta.

**VisA, dati di sviluppo.** Sistema completo, media dei 12 prodotti: 96,5 con 1 foto, 97,1 con 2, 97,8 con 4 (LoupeAD
94,3, 95,2 e 96,4). Serve una conferma su schede o altri pezzi rigidi mai usati.
