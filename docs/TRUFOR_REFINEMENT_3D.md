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

## Confronto con HexMIL

Il [paper HexMIL](https://arxiv.org/html/2608.05101v1) riporta F1 di classificazione, IoU e Pointing Game. L'F1 di classificazione non misura la segmentazione voxel per voxel. Nel [codice di valutazione](https://github.com/opontorno/hexmil/blob/main/eval_volume.py), le metriche XAI volumetriche vengono raccolte sulla slice `coord_z`, dopo smoothing e normalizzazione della mappa. Il confronto principale di questo esperimento usa invece tutti i voxel della CT.

Un report secondario può adottare quella convenzione di slice, mantenendo distinto il risultato volumetrico:

```powershell
python -m tesi_m3d.trufor_refine evaluate --split valid `
    --output outputs\trufor\refine3d\valid_xai --xai-slice-report --session-hours 4
```

Questa opzione richiede SciPy, incluso nell'extra già esistente `.[train]`. Scrive `xai_slice_report.json` con IoU a 0,3/0,5/0,7 e Pointing Game per sorgente e raffinatore. Usa `coord_z` soltanto dopo l'inferenza, per scegliere il piano valutato. Non è una riproduzione delle tabelle OOD di HexMIL: servirebbero anche i suoi checkpoint e gli stessi generatori non visti. La normalizzazione min-max delle mappe XAI non viene applicata alle probabilità usate per la segmentazione volumetrica.

## Inferenza su una nuova CT

Il seguente comando usa soltanto immagini e spacing. Sostituire percorso e spacing con quelli reali:

```powershell
python -m tesi_m3d.trufor_refine predict `
    --scan-dir 'D:\CT_sospetta' --spacing-zyx 2.5 0.7 0.7 `
    --output outputs\trufor\refine3d\prediction_ct
```

Servono entrambi i checkpoint: quello del raffinatore e quello TruFor sorgente. L'output contiene `probabilities.npy`, `mask.npy` e `prediction.json`, in ordine z,y,x. Hash, soglia e geometria sono registrati nel JSON. Il comando rifiuta output non vuoti o sovrapposti alle immagini e ai run sorgente.
