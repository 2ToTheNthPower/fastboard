#!/usr/bin/env bash
# Download real-world tfevents files from public HuggingFace model repos
# (written by torch.utils.tensorboard via the HF Trainer, 2022-2024).
# These exercise fastboard's parser against data we did not write ourselves.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=testdata/hf
mkdir -p "$OUT"

fetch() {
  local repo="$1" file="$2" dest="$3"
  mkdir -p "$OUT/$(dirname "$dest")"
  if [ ! -f "$OUT/$dest" ]; then
    echo "fetching $repo/$file"
    curl -sfL "https://huggingface.co/$repo/resolve/main/$file" -o "$OUT/$dest"
  fi
}

# roberta POS tagger fine-tune, 2024 (HF Trainer / torch writer)
fetch "w11wo/indonesian-roberta-base-posp-tagger" \
  "runs/Feb19_11-00-22_bookbot-h100/events.out.tfevents.1708340422.bookbot-h100.8811.0" \
  "roberta_posp/run1/events.out.tfevents.1708340422.bookbot-h100.8811.0"
fetch "w11wo/indonesian-roberta-base-posp-tagger" \
  "runs/Feb19_11-00-22_bookbot-h100/events.out.tfevents.1708340574.bookbot-h100.8811.1" \
  "roberta_posp/run1/events.out.tfevents.1708340574.bookbot-h100.8811.1"

# ViT gender classifier, 2022
fetch "rizvandwiki/gender-classification" \
  "runs/events.out.tfevents.1670316283.4ed123ecb4ea" \
  "gender_classification/events.out.tfevents.1670316283.4ed123ecb4ea"

# wav2vec2 fine-tune, 2022 — includes a torch add_hparams session file
fetch "Khalsuu/filipino-wav2vec2-l-xls-r-300m-official" \
  "runs/May13_03-26-02_b93b174d3505/events.out.tfevents.1652412449.b93b174d3505.96.0" \
  "wav2vec2_filipino/run1/events.out.tfevents.1652412449.b93b174d3505.96.0"
fetch "Khalsuu/filipino-wav2vec2-l-xls-r-300m-official" \
  "runs/May13_03-26-02_b93b174d3505/1652412449.0586677/events.out.tfevents.1652412449.b93b174d3505.96.1" \
  "wav2vec2_filipino/run1/hparams/events.out.tfevents.1652412449.b93b174d3505.96.1"

du -sh "$OUT"
find "$OUT" -type f -name "*tfevents*" | sort
