# Downloading NWPU-Crowd and JHU-CROWD++ (Phase 7)

These two public dense-crowd datasets are for fine-tuning CSRNet. You download them yourself, and when
both pass the checks in section 5, say **"downloaded"**. Links, sizes and terms were checked on
1 November 2026.

## 1. What to download

| Dataset | Download | Size | Images (with labels) | Splits |
|---|---|---|---|---|
| NWPU-Crowd, recommended part | Image parts 1–4, `jsons.zip`, split files | **14.96 GB** | 4,000 (3,609) | train 3,109, val 500 |
| NWPU-Crowd, optional part | Image parts 5a and 5b | 4.43 GB | 1,109 (0) | test only |
| JHU-CROWD++ | `jhu_crowd_v2.0.zip` | about 2.87 GB | 4,372 (4,372) | train 2,272, val 500, test 1,600 |

**Skip NWPU parts 5a and 5b.** They hold only test images (4001–5109), and NWPU keeps its test labels
private, so they can't be used for training or for our evaluation. NWPU will therefore be evaluated
on its val split. JHU's test labels are included in its download, so JHU is evaluated on test. Part 4
does include some unlabelled test images (3610–4000), which can't be avoided.

The 2.87 GB for JHU comes from a third-party listing, not the official mirrors.

**Time:** at 1 MB/s (8 Mbit/s), NWPU takes about 4.2 hours and JHU about 50 minutes.

**Disk:** allow about 37 GB while unzipping: about 18 GB of zips plus about 19 GB unzipped. The zips
can be deleted once section 5 passes. Drive D: has 134 GB free. The processed density maps will take
extra space; I'll measure that in the next step.

## 2. Licence: read this before downloading

Both datasets allow **academic and non-commercial use only**. JHU says outright that downloading means
you accept its terms, and NWPU grants use on condition you agree to its licence. Both are collections
of images taken from the internet, and JHU states that its images are not its own property.

| | NWPU-Crowd ([`readme.md`](https://huggingface.co/datasets/Junyu3/NWPU-Crowd/blob/main/readme.md)) | JHU-CROWD++ ([terms of use](http://www.crowd-counting.com/terms-of-use.html)) |
|---|---|---|
| Allowed | Academic research, teaching, publications, personal experimentation | The same |
| Commercial use | Not allowed, including any derivative work | Not allowed, including any derivative work |
| Sharing | **"You do not distribute this dataset or modified versions"** | No reproducing, copying or reselling any image or derived data for commercial purposes |
| Credit | Reference the dataset in any work that uses it | Reference both papers below in any publication |
| If you appear in an image | Contact NWPU; they remove it | Contact VIU-Lab; they remove it |

The "MIT license" shown on NWPU's GitHub repo covers its sample code, not the dataset.

**What this means for the project** (my reading, not legal advice):
- Images, resized copies and density maps stay on this machine. `data/**` is already git-ignored.
- Treat the fine-tuned weights as a derivative work: fine for the thesis and demo, but not for any
  paid or commercial deployment. Never commit or share them as a product.
- Keep any dataset images in the thesis to a few credited examples, and ask your guide if unsure.

**Citations for the thesis:**
- Q. Wang, J. Gao, W. Lin, X. Li, "NWPU-Crowd: A Large-Scale Benchmark for Crowd Counting and
  Localization", IEEE T-PAMI. DOI 10.1109/TPAMI.2020.3013269.
- V. A. Sindagi, R. Yasarla, V. M. Patel, "Pushing the frontiers of unconstrained crowd counting: New
  dataset and benchmark method", ICCV 2019.
- V. A. Sindagi, R. Yasarla, V. M. Patel, "JHU-CROWD++: Large-Scale Crowd Counting Dataset and A
  Benchmark Method", Technical Report 2020.

## 3. Download JHU-CROWD++ first

Start here, because its links are the uncertain ones. First create the folders, from the project root:

```powershell
cd "D:\Final Year Claude\nashik-kumbh-stampede-predictor"
New-Item -ItemType Directory -Force data\public\downloads, data\public\nwpu\images, data\public\nwpu\jsons, data\public\jhu | Out-Null
```

The [official page](http://www.crowd-counting.com/) offers three mirrors. All three failed from a script, so **I could not confirm any of them works**.
Try them in a browser:

| Mirror | Result from my script |
|---|---|
| [Google Drive](https://drive.google.com/open?id=1FkdvHyAom1B2aVj6_jZpZPW01sQNiI7n) | HTTP 500 |
| [OneDrive](https://1drv.ms/u/s!Aj7B0pEiAPjPanNBeTNizp-S6A4?e=VByfmv) | HTTP 403 |
| [Dropbox](https://www.dropbox.com/sh/zitninf76gqgvk0/AABT3UAdd6H4mycBxQK_8r2ha?dl=0) | Folder named `jhucrowd_v2.0` exists, but "download all" returned an empty zip |

Save the file as `data\public\downloads\jhu_crowd_v2.0.zip`. If Drive works in the browser but is slow
or interrupted, you can also try this (untested):

```powershell
venv\Scripts\gdown 1FkdvHyAom1B2aVj6_jZpZPW01sQNiI7n -O data\public\downloads\jhu_crowd_v2.0.zip
```

**If no mirror works,** tell me, and we can go ahead on NWPU alone. The authors' contact is
vishwanathsindagi@jhu.edu. A community copy is listed on [hyper.ai](https://hyper.ai/en/datasets/17179),
but it isn't an official release, so use it only as a last resort.

## 4. Download NWPU-Crowd

The working source is [Hugging Face](https://huggingface.co/datasets/Junyu3/NWPU-Crowd), which NWPU's
[official sample-code README](https://github.com/gjy3035/NWPU-Crowd-Sample-Code) points to. No login is
needed. Run this in PowerShell from the project root:

```powershell
$base = "https://huggingface.co/datasets/Junyu3/NWPU-Crowd/resolve/main"
foreach ($f in "readme.md", "train.txt", "val.txt", "test.txt") {
    curl.exe -L -C - --retry 20 --retry-all-errors --retry-delay 10 -o "data\public\nwpu\$f" "$base/$f"
}
foreach ($f in "jsons.zip", "images_part1.zip", "images_part2.zip", "images_part3.zip", "images_part4.zip") {
    curl.exe -L -C - --retry 20 --retry-all-errors --retry-delay 10 -o "data\public\downloads\$f" "$base/$f"
}
```

**If the Wi-Fi drops, run the same block again.** It continues each file from where it stopped and
skips finished ones. Use `curl.exe`, not `curl`, which in PowerShell is a different command.

The other official NWPU links are not needed: the CrowdBenchmark share returned an error page, the
OneDrive link looped through redirects from my script, and I did not test Baidu.

**Check the downloads.** Interrupted downloads can corrupt a file, and this takes a few minutes:

```powershell
$sha = @{
    "jsons.zip"        = "58d1aec986e4a4ce005015ad72f0aee0edda1c6eaa2a56a3ca2f85189f179e30"
    "images_part1.zip" = "f27e4371323f0251ef3828df00a6603abbfaf1ccb42be285fa94e5bf3ec05345"
    "images_part2.zip" = "8990b84033e74e352635f104b48ec6633cfe4936776de0fbfdd8ee004c7d5bc8"
    "images_part3.zip" = "fd1fdb7a4d76a759d5af284c02dd55bc9d9806cfa508ee8c73378643cb0a5d2c"
    "images_part4.zip" = "0f535c1063d91e3e1ced54c594346d20c8ab3c366e7f73915b5ed35c12a2601b"
}
foreach ($f in $sha.Keys) {
    $ok = (Get-FileHash "data\public\downloads\$f" -Algorithm SHA256).Hash -eq $sha[$f]
    "{0,-18} {1}" -f $f, $(if ($ok) { "OK" } else { "BAD: delete it and download again" })
}
```

## 5. Unzip and check

**The NWPU zips have no folder inside them,** so each one must be unzipped into the right folder, as
below. Otherwise thousands of files land loose in the current folder.

```powershell
foreach ($p in 1..4) { tar.exe -xf "data\public\downloads\images_part$p.zip" -C data\public\nwpu\images }
tar.exe -xf data\public\downloads\jsons.zip -C data\public\nwpu\jsons
tar.exe -xf data\public\downloads\jhu_crowd_v2.0.zip -C data\public\jhu
```

JHU's official code expects a top folder called `jhu_crowd_v2.0`, but I couldn't look inside its zip. If
that folder appears, move its contents up one level:

```powershell
if (Test-Path data\public\jhu\jhu_crowd_v2.0) { Move-Item data\public\jhu\jhu_crowd_v2.0\* data\public\jhu\; Remove-Item data\public\jhu\jhu_crowd_v2.0 }
```

The result should look like this:

```
data\public\
├── downloads\            the zips (delete after the check below passes)
├── nwpu\
│   ├── images\           0001.jpg ... 4000.jpg
│   ├── jsons\            0001.json ... 3609.json
│   └── readme.md, train.txt, val.txt, test.txt
└── jhu\
    ├── train\            images\*.jpg, gt\*.txt, image_labels.txt
    ├── val\              the same
    └── test\             the same
```

Run this check. Every line should say OK:

```powershell
$checks = @(
    @("data\public\nwpu\images", "*.jpg", 4000), @("data\public\nwpu\jsons", "*.json", 3609),
    @("data\public\jhu\train\images", "*.jpg", 2272), @("data\public\jhu\train\gt", "*.txt", 2272),
    @("data\public\jhu\val\images", "*.jpg", 500), @("data\public\jhu\val\gt", "*.txt", 500),
    @("data\public\jhu\test\images", "*.jpg", 1600), @("data\public\jhu\test\gt", "*.txt", 1600)
)
foreach ($c in $checks) {
    $n = (Get-ChildItem $c[0] -Filter $c[1] -ErrorAction SilentlyContinue | Measure-Object).Count
    "{0,-32} {1,5} of {2,5}  {3}" -f $c[0], $n, $c[2], $(if ($n -eq $c[2]) { "OK" } else { "CHECK" })
}
foreach ($c in @(@("train", 3109), @("val", 500), @("test", 1500))) {
    $n = (Get-Content "data\public\nwpu\$($c[0]).txt" | Measure-Object -Line).Lines
    "{0,-32} {1,5} of {2,5}  {3}" -f "nwpu $($c[0]).txt", $n, $c[1], $(if ($n -eq $c[1]) { "OK" } else { "CHECK" })
}
```

Then say **"downloaded"**. If you only have NWPU, say so.

## 6. Notes for the next steps

These are checked facts that the loaders and the evaluation have to handle:

- **NWPU labels:** one JSON per image with `img_id`, `human_num` and `points`, in `x, y` order. Train and
  val image numbers overlap in range (train up to 3169, val from 3098), so the split must come from
  `train.txt` and `val.txt`, not from the number.
- **JHU labels:** each `gt\*.txt` line starts with `x y`, which is all we need. `image_labels.txt` holds
  the per-image count and weather label.
- **Very large images:** NWPU averages 2191×3209 and reaches 4028×19044, so resizing is essential. JHU's
  own preparation code limits images to between 512 and 2048 px per side.
- **Empty images:** NWPU has 351 images with nobody in them across the whole dataset. JHU has 6, and
  its 106 distractor images are a separate label: most of them do contain annotated people. The density
  map for an image with no people must be all zeros.
- **If NWPU is added later:** its val split is divided into two fixed halves, one for early stopping and
  one as a held-out test, so that no score comes from data that chose the model.
- **Published numbers that disagree:** the JHU paper's HTML says 2,722 training images, but JHU's own
  code says 2,272, which is the number that adds up to 4,372. NWPU's head count is 2,133,238 in its
  `readme.md` and 2,133,375 in the paper. Check these before quoting them in the thesis.

## What arrived (JHU-CROWD++, 1 November 2026)

The real download matched the layout and counts above, and the labels are consistent; see
`results/jhu_dataset_check.md`. It also has a stray `val/images/val.txt`, a list of file names that
the loader ignores. NWPU has not been downloaded.

## Sources

- NWPU-Crowd: [dataset files and `readme.md`](https://huggingface.co/datasets/Junyu3/NWPU-Crowd),
  [sample-code README](https://github.com/gjy3035/NWPU-Crowd-Sample-Code),
  [project page](https://gjy3035.github.io/NWPU-Crowd-Sample-Code/),
  [paper](https://arxiv.org/abs/2001.03360).
- JHU-CROWD++: [official site](http://www.crowd-counting.com/),
  [terms of use](http://www.crowd-counting.com/terms-of-use.html),
  [paper](https://arxiv.org/abs/2004.03597),
  [third-party listing with the 2.87 GB size](https://hyper.ai/en/datasets/17179).
