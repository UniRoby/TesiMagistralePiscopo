# Generalizzazione Pix2Pix → Diffusion con context e refine3d

## Obiettivo e stato dell'esperimento

L'esperimento misura la capacità dei checkpoint addestrati su Pix2Pix di
localizzare aggiunte e rimozioni prodotte da Diffusion. Si confrontano TruFor
context e lo stesso modello seguito dal raffinatore residuo 3D. Entrambi i
checkpoint sono congelati: non si effettuano training, selezione di checkpoint
o calibrazione sui dati Diffusion.

Il codice e i controlli del protocollo sono disponibili. Al momento della
stesura non sono ancora disponibili risultati verificati su Diffusion: questo
file descrive il protocollo, non dimostra un miglioramento.

## Dati, split e controlli

I CSV ufficiali in `metadata/m3dsynth` definiscono generatore, paziente,
serie e split. Il test Diffusion comprende, prima di eventuali esclusioni,
672 CT manipolate: 426 aggiunte e 246 rimozioni, appartenenti a 127 pazienti.
Il conteggio è stato verificato nei metadati locali. Non si usano i dati
Diffusion assegnati a train o valid, anche quando presenti sul disco.

La preparazione confronta gli `orig_id` target con train e valid del manifest
sorgente, comprese le sue esclusioni, e blocca qualunque sovrapposizione.
Registra i percorsi, le firme dei file, i percentili, lo spacing z,y,x e la
geometria di ogni CT. Verifica continuità delle TIFF e compatibilità delle
maschere; eventuali slice finali della maschera eccedenti sono tagliate solo
quando vuote, secondo le regole già usate per Pix2Pix.

La politica predefinita per maschere manipolate completamente vuote è `error`:
la preparazione scrive un rapporto diagnostico e non un nuovo manifest.
La sola esclusione ammessa tramite `--empty-mask-policy exclude` è esplicita e
registrata, e va dichiarata prima dell'inferenza dopo aver esaminato il problema
delle annotazioni. File mancanti e incompatibilità geometriche restano errori.
Numeri di CT e pazienti effettivamente valutati vanno ricavati dai report finali.

Sono incluse solo CT manipolate. Le CT autentiche già valutate con i medesimi
checkpoint non costituiscono nuova evidenza sul generatore target: i loro
risultati restano nei report Pix2Pix. Nel report Diffusion l'assenza di reali
produce una variazione FP autentici `null`, non zero.

## Modelli, preprocessing e soglie congelate

| Elemento | File sorgente | Identità attesa dell'esperimento Pix2Pix |
|---|---|---|
| Manifest sorgente | `outputs/trufor/manifest.json` | `a81ff8bf3916e5718357f09c2ea00f1ec3a121ab926c12a4be4dc32260032c07` |
| TruFor context | `outputs/trufor/context/best.pt` | SHA-256 `b9a246992e17f8c4ae702e1c2e15941dfa47496c15bb3f16e9d501cfffe540d2` |
| Refine3D | `outputs/trufor/refine3d/run/best.pt` | SHA-256 `c37c5faa870b1abbd49f673a13ff642235b77cde15f0ec0dee24785c4fba7f90` |
| Calibrazione | `outputs/trufor/refine3d/valid/calibration.json` | Validazione completa Pix2Pix, 519 CT |

Le identità sopra documentano il run di riferimento; il codice controlla la
coerenza fra i file effettivamente forniti, i contratti dei checkpoint e la
calibrazione. Prima dell'esperimento sul laboratorio confrontare gli hash con
questa tabella. Non rigenerare o sostituire il manifest Pix2Pix.

Le soglie vengono lette dal JSON di calibrazione: `source_threshold` = 0,99
per context e `threshold` = 0,97 per refine3d (nel JSON possono comparire le
corrispondenti rappresentazioni float32). Non si sceglie una soglia osservando
il test Diffusion. Il manifest di training/calibrazione e quello di valutazione
restano distinti; hash del target e del file di calibrazione identificano anche
la ripresa dell'inferenza.

Si conserva la ricetta Pix2Pix: percentili 1 e 99 dei voxel non nulli calcolati
per ciascuna CT, normalizzazione limitata a [0,1] e griglia nativa senza
ricampionamento. Lo spacing deriva da `LIDC.csv`. Context esamina tutte le slice
con le slice vicine; refine3d riceve la CT normalizzata, le probabilità continue
del context e lo spacing. Si mantengono halo e inferenza a blocchi già verificati
per il raffinatore. Le maschere non entrano nei modelli e non scelgono la regione
di inferenza: servono ai controlli delle annotazioni, alle metriche e alle
anteprime. Non serve la CT autentica appaiata.

## Esecuzione sul PC del laboratorio

Aprire PowerShell nella repository e attivare lo stesso ambiente Python già
usato con successo per TruFor. Conservare il checkout `external/TruFor` e i due
checkpoint. Non occorre la cache delle patch di training di refine3d.

La struttura scaricata è:

```text
D:\Dataset Tesi Piscopo\diffusion\diffusion\scan\<img_id>\slide0000.tiff
D:\Dataset Tesi Piscopo\diffusion\diffusion\label\<img_id>\slide0000.tiff
```

`--data-root` termina alla prima cartella `diffusion`: il loader aggiunge il nome
del generatore, seguito da `scan` o `label`.

Dopo aver trasferito il codice aggiornato sul laboratorio:

```powershell
Set-Location 'C:\Tesi Magistrale Piscopo\TesiMagistralePiscopo'
Test-Path 'D:\Dataset Tesi Piscopo\diffusion\diffusion\scan'
Test-Path 'D:\Dataset Tesi Piscopo\diffusion\diffusion\label'
Get-FileHash outputs/trufor/context/best.pt -Algorithm SHA256
Get-FileHash outputs/trufor/refine3d/run/best.pt -Algorithm SHA256
```

Preparare il manifest del solo test Diffusion:

```powershell
python -m tesi_m3d.trufor prepare-external `
  --generator diffusion `
  --data-root 'D:\Dataset Tesi Piscopo\diffusion' `
  --source-manifest outputs/trufor/manifest.json `
  --cache-dir outputs/trufor/generalization/diffusion/cache `
  --output outputs/trufor/generalization/diffusion/manifest.json

if ($LASTEXITCODE -ne 0) { throw 'Preparazione Diffusion fallita: leggere errore e rapporto diagnostico.' }
```

La prima preparazione legge immagini e maschere di tutte le CT selezionate;
può richiedere tempo anche senza utilizzo della GPU. Attendere `Preparation
complete`. Una preparazione interrotta si rilancia con lo stesso comando:
riutilizza le informazioni delle CT già presenti nella cache dei percentili.

Valutare context e refine3d insieme, con metriche XAI e heatmap nella stessa
inferenza. Il comando OOD abilita XAI automaticamente; il flag esplicito qui
sotto documenta il protocollo. Occorre SciPy, incluso nell'extra esistente
`.[train]`. La verifica della dipendenza avviene prima dell'inferenza.

```powershell
python -m tesi_m3d.trufor_refine evaluate-external `
  --source-manifest outputs/trufor/manifest.json `
  --manifest outputs/trufor/generalization/diffusion/manifest.json `
  --base-checkpoint outputs/trufor/context/best.pt `
  --checkpoint outputs/trufor/refine3d/run/best.pt `
  --calibration outputs/trufor/refine3d/valid/calibration.json `
  --output outputs/trufor/generalization/diffusion/test_xai `
  --xai-slice-report `
  --session-hours 4

if ($LASTEXITCODE -ne 0) { throw 'Valutazione Diffusion fallita: leggere il primo errore.' }
```

Si usa una sola inferenza del context per CT, dalla quale sono calcolate sia
le metriche sorgenti sia quelle raffinate. Non vengono salvate tutte le mappe
volumetriche o create patch di training. Dopo `Evaluation paused`, ripetere
esattamente il comando di valutazione, senza `--resume`: le CT completate sono
riutilizzate. Il limite viene controllato fra CT e una CT lunga può superarlo.
Non cambiare checkpoint, manifest, calibrazione o dati durante una ripresa.
Un output appartenente a un altro protocollo viene rifiutato.

La directory `test_xai` evita di mescolare questo protocollo con un'eventuale
valutazione precedente senza XAI. Il manifest target già preparato si riusa.
Le vecchie statistiche volumetriche non contengono le mappe necessarie alle
nuove metriche: se l'inferenza senza XAI è già stata eseguita, occorre una nuova
esecuzione. Le riprese di `test_xai` invece conservano anche i risultati XAI e
le heatmap già completati.

### Metriche sulla slice annotata e heatmap

Per ogni CT manipolata si usa esclusivamente la slice `coord_z` dei CSV, dopo
l'inferenza sull'intero volume. Per entrambi i modelli la mappa continua viene
filtrata con gaussiana `sigma=max(1,0.03*max(H,W))`, poi normalizzata min-max con
denominatore `max-min+1e-8`, secondo la stessa funzione già usata su Pix2Pix.
Si calcolano IoU della mappa binarizzata a 0,3/0,5/0,7 e Pointing Game, pari a 1
quando il massimo della mappa cade nella maschera, altrimenti 0. I massimi a pari
merito seguono il primo indice restituito da argmax; una mappa costante non è
evidenza di localizzazione anche se quel punto cade casualmente nella maschera.

Le medie sono macro per CT, complessive e separate per aggiunte/rimozioni.
Pointing Game è salvato come frazione [0,1], da moltiplicare per 100 per esprimerlo
in percentuale. Si registrano denominatore ed esclusioni per coordinate
mancanti, coordinate fuori volume o maschera vuota su `coord_z`. Non si cerca una
slice alternativa più favorevole; la CT resta inclusa nelle metriche volumetriche.
Un gruppo senza casi XAI validi ha medie `null`.

Le soglie operative restano 0,99 per context e 0,97 per refine3d. Lo smoothing,
la normalizzazione XAI e le soglie 0,3/0,5/0,7 non modificano la segmentazione.

Per limitare spazio e scritture si salvano heatmap di una sola slice per un
massimo predefinito di sei CT: i primi tre ID di aggiunta e i primi tre di
rimozione, ordinati lessicograficamente. La selezione è indipendente dai risultati;
non garantisce di includere sia successi sia errori. Le figure non costituiscono
un campione rappresentativo delle prestazioni. Una CT selezionata senza slice
XAI valida è registrata tra le esclusioni e non produce heatmap.

Per specificare altri casi, aggiungere al comando, prima di iniziare:

```powershell
--heatmap-cases diffusion/inj_123 diffusion/rem_456
```

Gli ID qui sopra sono esempi: sostituirli con ID presenti nel manifest di test.
Le figure affiancano CT, maschera, probabilità originali e mappe XAI di entrambi
i modelli, con scala cromatica comune [0,1]. Per le sole CT selezionate si
conservano anche due array `.npy` float32 delle probabilità sulla slice, utili
a ricreare le figure. Non si salvano mappe complete della CT. La selezione delle
heatmap è parte del protocollo di ripresa e non va cambiata nella stessa directory.

## Output e lettura dei risultati per la tesi

Tutti i nuovi file si trovano sotto `outputs/trufor/generalization/diffusion/`:

- `manifest.preparation.json`: conteggi ed eventuali esclusioni diagnosticate.
- `manifest.json`: CT incluse e riferimento al manifest sorgente.
- `cache/`: informazioni riutilizzabili su percentili e annotazioni.
- `test_xai/volumes/evaluation_protocol.json`: identità, coordinate XAI, casi heatmap e soglie delle anteprime.
- `test_xai/volumes/*.json` e `*.png`: conteggi per CT e confronto visivo appaiato.
- `test_xai/volumes/*-heatmaps.png` e `*-slice.npy`: heatmap e probabilità della sola slice selezionata.
- `test_xai/xai_slice_report.json`: metriche XAI per CT, medie per gruppo, denominatori, esclusioni e riferimenti alle heatmap.
- `test_xai/report.json`: risultato completo, con riepilogo XAI, scritto solo quando tutte le CT sono state valutate.

Nel report, `baseline` indica context e `calibrated` indica refine3d alle soglie
congelate Pix2Pix. Le medie macro di F1 e IoU sono calcolate per CT manipolata;
le metriche micro aggregano i conteggi voxel. Sono riportati anche precisione e
recall micro, distinti per tutte le manipolazioni, aggiunte e rimozioni. Il campo
`comparison.macro_f1_gain` è refine3d meno context sulle stesse CT.
`fixed_099` è un'analisi secondaria del raffinatore a 0,99, non una nuova soglia
operativa da scegliere dopo il test. Le anteprime primarie usano context 0,99 e
refine3d 0,97; la slice ha massima area annotata e non rappresenta da sola la CT.

Per il capitolo riportare: numero effettivo di CT/pazienti, esclusioni,
identità dei checkpoint, soglie e loro provenienza, F1/IoU macro e micro per
generatore e tipo di manipolazione, precisione/recall e variazione appaiata.
Conservare i JSON per le analisi successive; non riportare risultati prima del
completamento di tutte le CT previste.

## Limiti interpretativi

La generalizzazione riguarda un generatore non visto, all'interno di CT
derivate da LIDC. Non dimostra trasferimento ad altri ospedali o protocolli
clinici. Più CT manipolate possono derivare dallo stesso paziente o dalla
stessa anatomia: 672 CT non equivalgono a 672 pazienti indipendenti. Anche i
test Pix2Pix e Diffusion possono condividere pazienti del test ufficiale; la
separazione richiesta riguarda train/valid sorgenti rispetto al test target.

I prior usati per addestrare refine3d erano in-sample, senza cross-fitting.
Il raffinatore può migliorare o peggiorare su artefatti nuovi: entrambi gli
esiti rispondono alla domanda sperimentale. Il test Pix2Pix è già stato
esaminato durante lo sviluppo; va distinto da questo esperimento target.
Le metriche di localizzazione voxel per voxel non sono confrontabili
direttamente con F1 di classificazione o metriche su una sola slice.

## Verifiche del software

```powershell
python -m pytest tests/test_trufor.py tests/test_trufor_refine.py tests/test_trufor_external.py -q
```

I test usano piccoli volumi sintetici e controllano selezione dei dati,
leakage, identità, soglie, anteprime e ripresa. La verifica con i pesi ufficiali
resta condizionata alla loro disponibilità; integrità del download Diffusion,
memoria e durata reali si verificano sul laboratorio.
