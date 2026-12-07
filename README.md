# Tesi Magistrale Piscopo

Localizzazione patch-wise 3D di manipolazioni sintetiche locali in volumi CT,
ispirata a *Localization of Synthetic Manipulations in Western Blot Images* e
valutata sul dataset M3Dsynth.

Il branch `truFor-custom` aggiunge il confronto fra TruFor 2D adattato a Pix2Pix
e TruFor con contesto fra slice. Preparazione dei dati, ripresa delle sessioni
e comandi PowerShell sono descritti in
[TruFor Pix2Pix: metodo e workflow](docs/TRUFOR_PIX2PIX_WORKFLOW.md).

Il [raffinamento 3D di TruFor](docs/TRUFOR_REFINEMENT_3D.md) aggiunge una correzione voxel per voxel su patch 32x32x32, conservando il modello sorgente congelato.

## Struttura

- `src/tesi_m3d/`: dataset, patch 3D, modello, loss, inferenza e metriche.
- `metadata/m3dsynth/`: CSV ufficiali M3Dsynth versionati con il progetto.
- `configs/`: esperimenti cross-generator e baseline leave-generator-out.
- `scripts/`: training sintetico, conversione LIDC e altri entrypoint.
- `tests/`: test eseguibili senza il dataset medico.
- `docs/LAB_WORKFLOW.md`: procedura completa per il PC Windows del laboratorio.

## Setup Windows con Conda

Da Anaconda Prompt:

```bat
cd /d "C:\Tesi Magistrale Piscopo\TesiMagistralePiscopo"
conda create -n tesi-m3d python=3.11 -y
conda activate tesi-m3d
python -m pip install --upgrade pip
python -m pip install -e ".[dev,train,conversion]"
```

Verifica GPU:

```bat
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Test senza dati medici

```bat
python -m pytest -q -p no:cacheprovider
python scripts\smoke_synthetic_training.py
```

Il test patch extraction usa un volume finto `64x64x64`, patch `32x32x32` e
stride `16`. Deve produrre 27 patch. Lo smoke training controlla forward,
backward, checkpoint, heatmap e metriche; non produce risultati scientifici.

## Metadata

La pipeline distingue due tipi di CSV:

- `metadata/m3dsynth/data.csv`: record reali e manipolati, coordinate e `orig_id`.
- `metadata/m3dsynth/sets.csv`: split train/valid/test per paziente originale.
- `metadata/m3dsynth/centers.csv`: centri di crop ufficiali, conservati per confronti futuri.
- `metadata/m3dsynth/LIDC.csv`: serie LIDC richieste e mapping DICOM ufficiale.
- `C:\Tesi Magistrale Piscopo\Reale\metadata.csv`: manifest del download IDC;
  serve alla conversione per trovare i DICOM, ma non viene letto dal training.

I quattro CSV ufficiali M3Dsynth sono inclusi nella repo: non è più necessario
avere `../M3Dsynth/data` durante training e test.

## Dati laboratorio

La root passata a `--data-root` è `C:\Tesi Magistrale Piscopo`:

```text
C:\Tesi Magistrale Piscopo\
  pix2pix\
    Scan\<img_id>\slide0000.tiff ...
    label\<img_id>\slide0000.tiff ...
  real\
    scan\<orig_id>__<sdir_id>\slide0000.tiff ...
  Reale\
    lidc_idri\...\*.dcm
    metadata.csv
  TesiMagistralePiscopo\
```

Su Windows `Scan` e `scan` sono equivalenti. Per mantenere portabilità verso
Linux è comunque consigliato rinominare la cartella pix2pix in `scan`.

## Conversione LIDC DICOM in TIFF

Non usare `get_M3Dsynth.sh` per questa macchina: scaricherebbe di nuovo tutti i
generatori e la conversione originale usa primitive Unix. Eseguire prima una
sola serie:

```bat
python scripts\convert_lidc_to_tiff.py ^
  --dicom-root "C:\Tesi Magistrale Piscopo\Reale\lidc_idri" ^
  --download-metadata "C:\Tesi Magistrale Piscopo\Reale\metadata.csv" ^
  --output-root "C:\Tesi Magistrale Piscopo" ^
  --limit 1 --workers 1
```

Dopo il controllo, convertire tutte le 744 serie richieste:

```bat
python scripts\convert_lidc_to_tiff.py ^
  --dicom-root "C:\Tesi Magistrale Piscopo\Reale\lidc_idri" ^
  --download-metadata "C:\Tesi Magistrale Piscopo\Reale\metadata.csv" ^
  --output-root "C:\Tesi Magistrale Piscopo" ^
  --workers 2
```

## Primo training con pix2pix

Con il solo generatore pix2pix disponibile si può già verificare costruzione
del dataset patch-level, bilanciamento, training GPU e salvataggio checkpoint:

```bat
python -m tesi_m3d.train ^
  --config configs\train_pix2pix_test_cycle_diffusion.yaml ^
  --data-root "C:\Tesi Magistrale Piscopo" ^
  --device cuda
```

Il comando attuale allena e salva il checkpoint. La valutazione cross-generator
scientifica verrà eseguita quando `cycle` e `diffusion` saranno disponibili.

## Preprocessing

Il default v1 è la normalizzazione percentile, coerente con il codice M3Dsynth.
Il clipping HU fisso `[-1000, 400]` resta sospeso perché i TIFF ufficiali sono
valori raw convertiti in `uint16`, non HU direttamente garantiti.
