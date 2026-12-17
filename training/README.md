# Training a detection model on your own photos

Granulo's built-in engines are general. A model **fine-tuned on reviewed outlines of your own photos** (your rock,
light, cameras and distances) outlines fragments better, and the app can run it as a detection engine. This kit
takes you from reviewed photos in the app to a registered model, in six steps:

1. Review the outlines in the app.
2. `granulo export-dataset`
3. `granulo train tiles`
4. Train, with the notebook on a free GPU.
5. `granulo train evaluate`
6. `granulo models register`, and the model shows up as the engine `custom:<name>`.

The model is **Cellpose-SAM**, fine-tuned from the `cpsam_v2` base model. Read the licence note in the main
[README](../README.md#limits-and-licences) before commercial use: a fine-tuned model inherits it.

## What you need

| For | Needed |
|---|---|
| Steps 1-3, 5, 6 | The app (`uv sync`), plus the Cellpose extra for evaluation and for running trained models: `uv sync --extra cellpose` |
| Step 4 | A GPU. The notebook runs on a free Google Colab or Kaggle GPU. Training on a CPU is only practical for a smoke test |
| Data | To start, 20 or more reviewed photos; 50 or more from several sites is better. A few hundred fragments per photo is typical |

## 1. Choose photos and review their outlines

A model learns whatever its training outlines show, mistakes included, so this step decides the model's quality.

- **Choose photos like the ones the model will see:** several sites and rock types, sun and overcast, close-ups and
  wide shots. Train separate models for different photo types (handheld muckpile photos, bucket photos).
- **Run the best engine** (hybrid) on each photo, then **correct the outlines** in the Review step: delete wrong
  outlines, split rocks that were merged, merge rocks that were split, and draw the fragments that were missed.
- **Outline every fragment you can see in the analysis area**, down to the smallest measured size (12 px across in
  the working image). Cellpose learns every pixel outside an outline as background, so **rock left unoutlined
  teaches the model to ignore rock**. Where you cannot outline everything (beds of fines), exclude that part of the
  area; step 3 also drops tiles where less than half of the rock is outlined.
- **Exclude what is not rock** (people, machines, sky) from the analysis area. The scale balls are excluded
  automatically.

## 2. Export the reviewed outlines

```bash
uv run granulo export-dataset                       # every analysed photo, to training/data/export/
uv run granulo export-dataset --edited-only         # only photos whose outlines you edited
uv run granulo export-dataset --project 3480-127 --project 3480-128 --out training/data/export-pit-a
```

For each photo it writes the working image the outlines were drawn on, a 16-bit mask (one number per fragment), a
region map (outside the area, rock not outlined, void, fragment) and an entry in `dataset.json` (project, photo,
analysis, scale field, how much of the rock is outlined). `annotations.coco.json` holds the same outlines as COCO
polygons, for other training tools. `training/data/` is not committed to git.

## 3. Cut training tiles

```bash
uv run granulo train tiles training/data/export --zip
```

This writes `training/data/tiles/` and `training/data/tiles.zip` (to upload to the notebook):

- **Validation set:** 20 % of the photos (`--val`) are kept aside, whole, so the model is checked on photos it has
  not seen. Use `--split-by project` to keep whole projects aside, which is stricter.
- **Tiles** of 512 px (`--tile`). A tile is kept when at least 90 % of it is inside the analysis area
  (`--min-area`) and at least half of its rock is outlined (`--min-outlined`); pixels outside the area are blacked
  out.
- **Zoom.** `--zoom` resamples the photos first, and the trained model then runs at the same zoom in the app (it is
  recorded with the model). Check the fragment sizes the script prints: Cellpose trains on crops of 256 to 384 px,
  so if the largest fragments are wider than about 200 px, use `--zoom 0.5`; if the median is under 12 px, use
  `--zoom 2`.

## 4. Train

### On a free GPU (recommended)

1. Open `training/train_cellpose.ipynb` in [Google Colab](https://colab.research.google.com/) (*File > Upload
   notebook*) or [Kaggle](https://www.kaggle.com/code) (*File > Import notebook*), and switch the runtime to a GPU.
2. Run the cells in order. Upload `tiles.zip` when asked, and set `NAME` (for example `site-a-v1`).
3. The notebook trains, plots the losses, compares the model with `cpsam_v2` on the validation tiles, and downloads
   `<NAME>.zip` (about 1.2 GB: weights, `run.json` and the validation predictions).
4. Unzip it into `training/runs/`, so that you have `training/runs/<NAME>/<NAME>.pth` and `run.json`.

The tiles are crops of your photos, and the notebook uploads them to Google or Kaggle. If your photos must not leave
your company, train on your own GPU instead. When you are done, delete the session (*Runtime > Disconnect and delete
runtime* in Colab).

**Settings.** 100 epochs at a learning rate of 1e-5 (the Cellpose defaults) is a good start. If the validation loss
rises while the training loss keeps falling, the model is memorising your training photos: use fewer epochs or more
photos. Lower `BATCH` if the GPU runs out of memory.

### On your own GPU

The app installs the CPU build of PyTorch. In a separate Python environment with a CUDA build of PyTorch:

```bash
pip install "cellpose==4.2.1.1"
python training/train_local.py training/data/tiles --name site-a-v1 --epochs 100
```

### Smoke test on a CPU

To check the whole chain on a computer without a GPU (one epoch on two tiles; the model learns nothing useful):

```bash
uv sync --extra cellpose
uv run python training/train_local.py training/data/tiles --name smoke --epochs 1 --limit 2
```

On a 6-core desktop CPU (i7-8700) this took about a minute and 9 GB of memory. Then register the run (step 6) and
analyse a photo with it, to see the trained model work in the app; delete it afterwards (`models/custom/smoke/`).

## 5. Evaluate

Score the trained model against the base model on the validation tiles:

```bash
# with the predictions the notebook saved (fast):
uv run granulo train evaluate training/data/tiles \
    --pred training/runs/site-a-v1/val_pred/site-a-v1 --pred training/runs/site-a-v1/val_pred/cpsam_v2

# or run the models here, through the app's own Cellpose engine (slow on a CPU: about 80 s per 512 px
# tile on the test PC; the predictions are kept, so running it again takes seconds):
uv run granulo train evaluate training/data/tiles --model training/runs/site-a-v1 --model cpsam_v2
```

It prints a table and writes `evaluation.json` and `evaluation.md` to `training/data/tiles/evaluation/`:

| Column | Meaning |
|---|---|
| AP | TP / (TP + FP + FN): a predicted fragment matches a reviewed one when their overlap (IoU) is at least 0.5 |
| Precision, recall, F1 | Share of predicted fragments that are right; share of reviewed fragments found; their harmonic mean |
| Mean IoU | How closely the matched outlines follow the reviewed ones |
| P50, P80 and their errors | Sizes from the predicted outlines against the reviewed ones, in mm under each tile's scale |
| KS | Largest difference in share passing between the two size curves (0 = identical) |

Register the model if it beats the base model on AP and on the size errors. If it does not, review more photos, or
fix the outlines of the ones you have.

## 6. Register the model in the app

```bash
uv run granulo models register training/runs/site-a-v1 --label "Site A, handheld" --photo-type handheld
uv run granulo models list
uv run granulo models check custom:site-a-v1
```

This copies the weights to `models/custom/site-a-v1/` and writes `model.json`: the zoom the model runs at, the base
model, the tiles, the losses and the weights' SHA-256, which the app checks before every run. The model then
appears as an engine, **custom:site-a-v1**, listed under *Trained models*: choose it in *Settings > Fragment detection
> Engine*, or for one photo in its Detect step. Only the `model.json` card is committed to git, not the weights.

Trained models run on the Cellpose engine, the slowest engine on a CPU: about 6 minutes for a 1448 x 1086 photo
on the test PC (i7-8700), against under 2 minutes for the hybrid engine.

Register only weights you trained yourself or received from people you trust.

## Keep improving

Run the model on new photos, review them, export again and train a new version (`site-a-v2`). To continue from your
last model instead of `cpsam_v2`, set `BASE` in the notebook (or `--base` locally) to its weights file. Compare
versions with `granulo train evaluate` on the same validation tiles before you switch.

## Files

| File | What it does |
|---|---|
| `cellpose_train.py` | Training code shared by the notebook and `train_local.py` (`granulo train tiles` copies it into `tiles.zip`) |
| `train_cellpose.ipynb` | Step 4 on a Colab or Kaggle GPU |
| `train_local.py` | Step 4 on this computer |

Steps 2, 3, 5 and 6 are commands of the app: `granulo export-dataset`, `granulo train` and `granulo models`. Working folders: `training/data/` (exports
and tiles) and `training/runs/` (training runs). Neither is committed to git.
