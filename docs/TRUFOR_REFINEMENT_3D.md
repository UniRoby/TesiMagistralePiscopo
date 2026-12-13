# Raffinamento volumetrico di TruFor

Per il test dei checkpoint congelati Pix2Pix su Diffusion, vedere
[TRUFOR_GENERALIZATION_DIFFUSION.md](TRUFOR_GENERALIZATION_DIFFUSION.md).

Il modello sorgente è `outputs/trufor/context/best.pt`. TruFor esamina le slice intere e produce una probabilità continua per voxel. Una piccola rete 3D riceve queste probabilità insieme alla CT e allo spacing, e impara una correzione locale. L'esperimento misura se questa correzione migliora F1 e IoU senza aumentare i falsi positivi sulle CT autentiche.

## Modello e coordinate

Gli ingressi sono cinque canali: CT normalizzata, probabilità TruFor, spacing z, y e x in millimetri. Si conservano griglia e percentili del manifest esistente. Non si ricampionano le immagini. Un cubo di 32 voxel per lato può avere lati fisici diversi: 32 voxel non equivalgono a 32 mm.

Il raffinatore contiene tre convoluzioni 3D con 16 canali, kernel 3, dilatazioni 1, 2 e 4, attivazioni ReLU e una testa 1x1x1. Non usa pooling, BatchNorm o normalizzazioni spaziali. Il campo ricettivo è di 15 voxel per asse.

La rete aggiunge una correzione ai log-odds di TruFor. La testa parte da zero; l'uscita iniziale coincide numericamente con la probabilità sorgente, salvo il clipping a `[1e-6, 1-1e-6]` necessario per i logaritmi. Durante il training TruFor rimane congelato e non occupa memoria GPU: si usano le sue predizioni salvate.

Ogni patch di ingresso misura 32x32x32. La loss considera i 16x16x16 voxel centrali; gli otto voxel esterni per lato forniscono contesto. Fuori dalla CT, immagine e probabilità vengono estese replicando il bordo. I voxel esterni al volume sono esclusi dalla loss.

In inferenza si usano regioni restituite di 16x128x128, ciascuna con otto voxel di contesto per lato. Le regioni coprono tutta la CT senza buchi o duplicazioni. L'assenza di normalizzazioni spaziali e il campo ricettivo finito consentono di confrontare le uscite centrali di patch e blocchi più grandi. Il profiling misura anche questo scarto numerico.

## Dati e cache

Si riutilizzano split, esclusioni e percentili di `outputs/trufor/manifest.json`. La preparazione elabora una CT alla volta e salva soltanto le patch di training e le probabilità del pannello di validazione. Non conserva un secondo archivio completo di tutte le predizioni di training.

Per dieci epoche e 2.025 CT sono previste 81.000 patch. Le stime sui volumi attuali sono 20,08 GiB per gli ingressi e le annotazioni centrali, più 10,74 GiB per le probabilità del pannello di validazione. Metadati e intestazioni richiedono altro spazio; la preparazione controlla lo spazio libero e conserva una riserva di 1 GiB. La RAM contiene una sola CT e le sue mappe per volta, oltre ai modelli.

Per ogni epoca, una CT manipolata contribuisce due patch con foreground nel centro supervisionato, una negativa difficile e una negativa globale. Una CT autentica contribuisce due negative difficili e due globali. I negativi difficili hanno un centro falsamente positivo per TruFor a soglia 0,99 e un centro supervisionato interamente autentico. Se non se ne trovano, si usano negativi globali e si registra il ripiego. Le maschere servono al campionamento e alla loss durante il training.

Il piano delle patch è deterministico e cambia fra epoche. Flip e rotazioni di 90 gradi nel piano vengono applicati insieme a immagine, probabilità, target e validità; una rotazione dispari scambia anche lo spacing x/y. Quattro worker leggono la cache mediante memory mapping, con `persistent_workers` e prefetch di un batch. Il dataset è compatibile con lo spawn dei worker su Windows.

Ogni CT completata ha un marcatore scritto dopo gli array. Una preparazione interrotta riparte dal primo volume incompleto. La cache registra hash del checkpoint TruFor, manifest, firma dei dati, seed, epoche e geometria. Un'identità diversa richiede una nuova directory. `cache/summary.json` confronta il F1 sorgente su training e pannello di validazione e conta i ripieghi del sampler.

Le predizioni di training provengono da un modello che ha già visto quei pazienti. Questo esperimento non usa cross-fitting: la differenza fra gli errori sorgente sul training e quelli sulla validazione va riportata nella tesi.

## Comandi sul PC del laboratorio

Usare il branch aggiornato, dalla radice del progetto, nell'ambiente Python già utilizzato per TruFor. Servono il checkout `external/TruFor`, il manifest preparato e `outputs/trufor/context/best.pt`. Non occorre ripetere l'addestramento di TruFor o la sua preparazione dei percentili.

Prima controllare capacità e geometria su quattro patch di due CT di training:

```powershell
python -m tesi_m3d.trufor_refine profile --overfit-steps 200
if ($LASTEXITCODE -ne 0) { throw 'Profiling fallito: leggere outputs\trufor\refine3d\profile.json prima di continuare.' }
```

L'output predefinito è `outputs/trufor/refine3d/profile.json`. Per superare il controllo, il F1 aggregato delle patch positive a soglia 0,5 deve raggiungere 0,8, la frazione positiva sulle patch negative non deve superare 0,01 e la loss deve almeno dimezzarsi. Il report include anche F1 e falsi positivi a 0,99. La soglia 0,5 serve a verificare la capacità di memorizzazione; la selezione del checkpoint sul pannello resta a 0,99 e la soglia operativa verrà calibrata sulla validazione completa. Questi controlli non misurano la generalizzazione. `identity_max_error` deve essere al massimo `2e-6`; `tile_max_error` confronta blocchi e patch alla stessa precisione e deve essere al massimo `0.005` sulle probabilità. `precision_max_error` riporta separatamente lo scarto fra precisione mista e FP32 sulla patch.

Il profiling esegue TruFor su due CT intere e stima il costo della preparazione in base al numero di slice. La stima include lettura e inferenza dei casi campione, ma non rappresenta una misura precisa del tempo di scrittura di tutte le patch.

Preparare la cache:

```powershell
python -m tesi_m3d.trufor_refine prepare --session-hours 4
```

Se si interrompe al limite di sessione, ripetere lo stesso comando, senza `--resume`. La preparazione è completa quando `complete` vale `true` in `outputs/trufor/refine3d/cache/cache.json`. Questa fase può richiedere molte ore ed è separata dal budget del nuovo training.

Avviare il training:

```powershell
python -m tesi_m3d.trufor_refine train --session-hours 4
```

Per riprendere una sessione salvata:

```powershell
python -m tesi_m3d.trufor_refine train --session-hours 4 --resume
```

Il training richiede il profiling superato e la cache completa. Il file `configs/trufor_refine3d.yaml` fissa dieci epoche massime, batch 16, seed 42, AdamW con learning rate 0,001 e weight decay 0,0001, warm-up 5%, decadimento cosine e clipping a 1. La focal loss usa gamma 2 e pesi 0,75 per il foreground e 0,25 per lo sfondo, con media sui voxel validi. Si aggiunge la Dice loss sul foreground, calcolata per patch e mediata sul batch; le patch senza foreground contribuiscono soltanto alla focal loss. Entrambi i termini escludono i voxel esterni alla CT. La precisione mista segue la configurazione CUDA già usata.

Il limite cumulativo del nuovo run è 24 ore, incluse le validazioni e al netto della preparazione. `--session-hours` regola soltanto la singola sessione. Il raggiungimento del limite cumulativo produce `phase: budget_exhausted`: conserva `best.pt` e non dichiara completate le epoche mancanti. Un primo Ctrl+C richiede il salvataggio al punto sicuro successivo. Non cambiare configurazione, manifest o sorgente durante una ripresa.

Il pannello di validazione è quello del protocollo esistente: 20 aggiunte, 20 rimozioni e 10 CT autentiche. La selezione usa il F1 medio volumetrico a soglia 0,99. `epoch-000.json` e il checkpoint iniziale rappresentano la correzione nulla; se nessuna epoca migliora il pannello, `best.pt` conserva questo riferimento.

## Validazione, promozione e test

Valutare tutto lo split di validazione:

```powershell
python -m tesi_m3d.trufor_refine evaluate --split valid --session-hours 4
```

Ripetere lo stesso comando se compare `Evaluation paused`, senza `--resume`. L'output è `outputs/trufor/refine3d/valid/`. La valutazione conserva conteggi e anteprime per CT completata; non salva tutte le probabilità volumetriche. Le anteprime confrontano sorgente e raffinatore sulla stessa slice, entrambe a soglia 0,99, indicata nell'immagine.

`calibration.json` seleziona la soglia del raffinatore sulla griglia 0,01-0,99. La baseline viene calibrata sugli stessi volumi con la stessa regola. `report.json` contiene metriche volumetriche, precisione, richiamo, risultati per aggiunte e rimozioni, falsi positivi autentici e confronto appaiato. `promoted` è vero soltanto se il F1 medio migliora e i voxel falsamente positivi sulle CT autentiche non aumentano.

Avviare il test soltanto dopo aver esaminato la validazione:

```powershell
$cal = Get-Content outputs\trufor\refine3d\valid\calibration.json -Raw | ConvertFrom-Json
if ($cal.promoted) {
    python -m tesi_m3d.trufor_refine evaluate --split test --session-hours 4
} else {
    Write-Host 'Raffinatore non promosso: conservare il risultato negativo e analizzare la validazione.'
}
```

Il test usa checkpoint e soglie della validazione. Una valutazione sospesa riprende ripetendo il relativo comando. Il test di questo progetto è già stato esaminato: i nuovi risultati sono esperimenti successivi sullo stesso split, non una seconda conferma indipendente.

Per condividere i report conclusivi, includere solo i file esistenti fra quelli elencati:

```powershell
$files = @(
    'outputs\trufor\refine3d\profile.json',
    'outputs\trufor\refine3d\cache\summary.json',
    'outputs\trufor\refine3d\run\protocol.json',
    'outputs\trufor\refine3d\run\run.json',
    'outputs\trufor\refine3d\valid\calibration.json',
    'outputs\trufor\refine3d\valid\report.json',
    'outputs\trufor\refine3d\test\report.json'
)
$files | Where-Object { Test-Path $_ } | ForEach-Object { git add -f -- $_ }
Get-ChildItem outputs\trufor\refine3d\run\epoch-*.json -File |
    ForEach-Object { git add -f -- $_.FullName }
git diff --cached --stat
git commit -m "Add TruFor 3D refinement results"
git push
```

I checkpoint, gli array della cache e le directory `volumes` restano fuori da questi comandi.

## Risultati Pix2Pix per la tesi

Le tabelle seguenti riportano risultati in-domain: training e test usano manipolazioni
Pix2Pix, con split per paziente. F1 e IoU volumetrici sono medie per CT manipolata
(`macro_f1` e `macro_iou`), non metriche di classificazione della CT. Le CT autentiche
contribuiscono ai conteggi dei falsi positivi, non a queste medie. Precisione e richiamo
indicati come aggregati sono calcolati sommando TP, FP e FN sulle CT manipolate.
Le soglie operative sono state selezionate sulla validazione e congelate per il test.

### Selezione del checkpoint

Fonte: [run](../outputs/trufor/refine3d/run/run.json) e
[report delle epoche](../outputs/trufor/refine3d/run/epoch-002.json).
Il training comprende 8.100 patch per epoca, batch 16 e 5.070 aggiornamenti complessivi.
Dieci epoche, incluse le validazioni del pannello, hanno richiesto 3.547,68 secondi
(circa 59 minuti). Il checkpoint selezionato è quello dell'epoca 2.

| Epoca | Loss media di training | F1 medio sul pannello a 0,99 | Voxel FP sulle 10 CT autentiche |
|---:|---:|---:|---:|
| 0, correzione nulla | — | 0,79377 | 131.875 |
| 1 | 0,16885 | 0,83176 | 93.979 |
| 2, selezionata | 0,11543 | 0,85991 | 7.368 |
| 3 | 0,10143 | 0,85775 | 5.148 |
| 4 | 0,08999 | 0,83369 | 1.842 |
| 5 | 0,08398 | 0,85104 | 6.343 |
| 6 | 0,08169 | 0,85017 | 8.455 |
| 7 | 0,08014 | 0,84953 | 7.475 |
| 8 | 0,07854 | 0,85205 | 7.575 |
| 9 | 0,07585 | 0,85192 | 8.162 |
| 10 | 0,07748 | 0,85139 | 7.096 |

Il pannello contiene 40 CT manipolate (20 aggiunte e 20 rimozioni) e 10 autentiche.
La loss sulle patch continua a diminuire dopo il massimo di F1 sul pannello:
il checkpoint viene scelto tramite validazione, non tramite la loss di training.

### Segmentazione volumetrica e falsi positivi

Fonti: [validazione](../outputs/trufor/refine3d/valid/report.json),
[test](../outputs/trufor/refine3d/test/report.json) e
[test TruFor 2D](../outputs/trufor/continue_2d/test/report.json).
La validazione comprende 416 CT manipolate e 103 autentiche; il test comprende
565 CT manipolate e 152 autentiche.

| Split | Modello | Soglia operativa | F1 medio | IoU media | Voxel FP autentici | CT autentiche con almeno un FP |
|---|---|---:|---:|---:|---:|---:|
| Validazione | Context | 0,99 | 0,69324 | 0,55516 | 782.058 | 102/103 |
| Validazione | Context + raffinatore 3D | 0,97 | 0,77419 | 0,66072 | 177.744 | 79/103 |
| Test | TruFor 2D | 0,99 | 0,73824 | 0,60444 | 2.586.048 | 151/152 |
| Test | Context | 0,99 | 0,76745 | 0,63806 | 2.001.492 | 148/152 |
| Test | Context + raffinatore 3D | 0,97 | 0,84431 | 0,74505 | 695.756 | 115/152 |

Sul test, rispetto a context, il raffinatore aumenta il F1 medio di 7,69 punti
percentuali e riduce i voxel FP autentici del 65,24%. Il F1 migliora in 542 delle
565 CT manipolate; 23 peggiorano. I voxel FP diminuiscono in 140 CT autentiche,
aumentano in 8 e restano invariati in 4. Non tutte le CT migliorano.

| Modello sul test | F1 aggiunte (426 CT) | IoU aggiunte | F1 rimozioni (139 CT) | IoU rimozioni | Precisione aggregata, tutte le manipolazioni | Richiamo aggregato, tutte le manipolazioni |
|---|---:|---:|---:|---:|---:|---:|
| Context, soglia 0,99 | 0,75795 | 0,62389 | 0,79659 | 0,68148 | 0,76823 | 0,79402 |
| Context + raffinatore, soglia 0,97 | 0,83352 | 0,72685 | 0,87737 | 0,80082 | 0,87962 | 0,82890 |

### Analisi secondaria a soglia operativa 0,99

Questi valori del raffinatore provengono da `fixed_099`. La soglia 0,99 sul test
non sostituisce retroattivamente quella di 0,97 scelta sulla validazione.

| Split | Soglia del raffinatore | F1 medio | IoU media | Voxel FP autentici |
|---|---:|---:|---:|---:|
| Validazione | 0,99 | 0,76403 | 0,65065 | 59.698 |
| Test | 0,99 | 0,84588 | 0,74818 | 386.256 |

### Localizzazione XAI sulla slice annotata

Fonte: [report XAI del test](../outputs/trufor/refine3d/test_xai/xai_slice_report.json).
Sono presenti tutte le 565 CT manipolate di test, corrispondenti a 127 pazienti.
Per ciascuna CT si valuta soltanto `coord_z`, dopo smoothing gaussiano con
`sigma = max(1, 0.03 * max(H, W))` e normalizzazione min-max della mappa.
IoU e Pointing Game sono mediati per CT; nella tabella sono espressi in percentuale.

| Gruppo | CT | Modello | IoU XAI a 0,3 (%) | IoU XAI a 0,5 (%) | IoU XAI a 0,7 (%) | Pointing Game (%) |
|---|---:|---|---:|---:|---:|---:|
| Tutte le manipolazioni | 565 | Context | 64,17 | 81,30 | 50,31 | 100,00 |
| Tutte le manipolazioni | 565 | Context + raffinatore 3D | 61,99 | 81,97 | 52,76 | 100,00 |
| Aggiunte | 426 | Context | 65,19 | 81,45 | 49,65 | 100,00 |
| Aggiunte | 426 | Context + raffinatore 3D | 63,05 | 82,22 | 51,97 | 100,00 |
| Rimozioni | 139 | Context | 61,04 | 80,83 | 52,31 | 100,00 |
| Rimozioni | 139 | Context + raffinatore 3D | 58,75 | 81,21 | 55,17 | 100,00 |

Le soglie XAI 0,3/0,5/0,7 si applicano alla mappa normalizzata e non sono le soglie
operative 0,99/0,97 applicate alle probabilità di segmentazione.

| Soglia XAI | Differenza di IoU media, raffinatore meno context (punti percentuali) | CT migliorate | CT peggiorate |
|---:|---:|---:|---:|
| 0,3 | −2,17 | 4 | 561 |
| 0,5 | +0,68 | 372 | 193 |
| 0,7 | +2,45 | 563 | 2 |

Il Pointing Game verifica se il massimo della mappa elaborata cade dentro la
maschera: entrambi i modelli ottengono 565 centri su 565. Il risultato è saturo e
non discrimina i modelli. Non misura la delimitazione, la ricerca lungo l'asse z
o i falsi positivi nelle CT autentiche. La normalizzazione può valorizzare un
massimo relativo anche quando i punteggi assoluti sono sotto la soglia operativa:
`pix2pix/inj_2061` ha Pointing Game 1 per entrambi, ma F1 volumetrico del raffinatore
di circa 0,0157 alla soglia operativa 0,97.

Il raffinatore migliora la IoU XAI a 0,5 e 0,7, ma la peggiora a 0,3. Occorre
riportare tutte le soglie e non dedurre dalla sola IoU se la causa siano regioni
troppo estese o parti perse. Queste mappe descrivono punteggi di localizzazione;
non dimostrano la fedeltà causale di una spiegazione della decisione.

### Limiti delle conclusioni

Il test Pix2Pix era già stato esaminato durante lo sviluppo: i risultati sono
esplorativi sullo stesso split. Più CT manipolate possono derivare dallo stesso
paziente; le CT non vanno assunte indipendenti in eventuali analisi statistiche.
I priori di training sono in-sample, senza cross-fitting. Le metriche XAI sulla
slice annotata affiancano quelle volumetriche e non dimostrano generalizzazione
a generatori non visti.

## Confronto con HexMIL

Il [paper HexMIL](https://arxiv.org/html/2608.05101v1) riporta F1 di classificazione, IoU e Pointing Game. L'F1 di classificazione non misura la segmentazione voxel per voxel. Nel [codice di valutazione](https://github.com/opontorno/hexmil/blob/main/eval_volume.py), le metriche XAI volumetriche vengono raccolte sulla slice `coord_z`, dopo smoothing e normalizzazione della mappa. Il confronto principale di questo esperimento usa invece tutti i voxel della CT.

Un report secondario può adottare quella convenzione di slice, mantenendo distinto il risultato volumetrico:

```powershell
python -m tesi_m3d.trufor_refine evaluate --split valid `
    --output outputs\trufor\refine3d\valid_xai --xai-slice-report --session-hours 4
```

Questa opzione richiede SciPy, incluso nell'extra già esistente `.[train]`. Scrive `xai_slice_report.json` con IoU a 0,3/0,5/0,7 e Pointing Game per sorgente e raffinatore. Usa `coord_z` soltanto dopo l'inferenza, per scegliere il piano valutato. Non è una riproduzione delle tabelle OOD di HexMIL: servirebbero anche i suoi checkpoint e gli stessi generatori non visti. La normalizzazione min-max delle mappe XAI non viene applicata alle probabilità usate per la segmentazione volumetrica.

### Riferimenti bibliografici e comparabilità

I valori seguenti sono trascritti dalla tabella 2 della
[versione v1 del paper HexMIL](https://arxiv.org/html/2608.05101v1).
Sono riferimenti OOD, non una graduatoria con i nostri risultati Pix2Pix in-domain.

| Metodo nel paper | Training | Test | IoU pubblicata (%) | Pointing Game pubblicato (%) |
|---|---|---|---:|---:|
| HexMIL | Pix2Pix | CycleGAN | 40,0 | 66,1 |
| HexMIL | Pix2Pix | Diffusion | 46,7 | 75,6 |
| HexMIL | Media delle 12 direzioni OOD | Generatori non visti | 42,4 | 70,6 |

| Aspetto | Esperimento attuale context / raffinatore | HexMIL nel paper |
|---|---|---|
| Dominio delle tabelle principali | Pix2Pix → Pix2Pix, in-domain | Generatori diversi fra training e test, OOD |
| Supervisione spaziale | Maschere usate nel training | Nessuna maschera usata nel training |
| Mappa valutata | Punteggio di localizzazione | Mappa di attenzione |
| F1 | Segmentazione voxel per voxel, mediata per CT manipolata | Classificazione autentica/manipolata nella tabella 1 |
| Valutazione XAI nel codice locale | Slice `coord_z`, smoothing e min-max | Stessa convenzione per le metriche raccolte da `eval_volume.py` |

Per un confronto quantitativo vanno allineati generatore sorgente e destinazione,
casi di test, preprocessing delle mappe, soglia IoU e aggregazione. Il singolo
valore IoU della tabella 2 non identifica quale delle tre soglie del codice sia
stata usata: questo punto resta da verificare prima di un confronto diretto.
PG 100% in-domain non dimostra superiorità rispetto al PG OOD di HexMIL.
Le nuove valutazioni su Diffusion e CycleGAN dovranno conservare checkpoint e
soglie operative selezionati su Pix2Pix, includendo le metriche XAI nella stessa
esecuzione; il percorso è documentato nella guida alla generalizzazione.

## Inferenza su una nuova CT

Il seguente comando usa soltanto immagini e spacing. Sostituire percorso e spacing con quelli reali:

```powershell
python -m tesi_m3d.trufor_refine predict `
    --scan-dir 'D:\CT_sospetta' --spacing-zyx 2.5 0.7 0.7 `
    --output outputs\trufor\refine3d\prediction_ct
```

Servono entrambi i checkpoint: quello del raffinatore e quello TruFor sorgente. L'output contiene `probabilities.npy`, `mask.npy` e `prediction.json`, in ordine z,y,x. Hash, soglia e geometria sono registrati nel JSON. Il comando rifiuta output non vuoti o sovrapposti alle immagini e ai run sorgente.
