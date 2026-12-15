#!/bin/bash
# runs one stage inside the cluster container (called by submit_rcp.sh).
#   bash scripts/run_extract.sh STAGE PATIENTS RESULTS NPROC [MODELS]
# stages: extract, split, train (CHB-MIT); szcore, rescore (PATIENTS = the
# SzCORE dataset); gpucheck.
set -euo pipefail

STAGE="${1:?stage}"
PATIENTS="${2:-all}"
PATIENTS="${PATIENTS//,/ }"         # submit_rcp.sh sends them comma-separated
RESULTS="${3:?results folder}"
NPROC="${4:-4}"
MODELS="${5:-}"
[ "${MODELS}" = "-" ] && MODELS=""
RAW_SRC="${RAW_SRC:-/ro/szcore/raw/physionet.org/files/chbmit/1.0.0}"

DATA="${RESULTS}/chbmit_raw"
SPLIT="${RESULTS}/chbmit_split"
RAW_ARGS=()
PARQUET="_calc_sc"
if [ "${RAW:-0}" = "1" ]; then       # the deep models, on the signal
    SPLIT="${RESULTS}/chbmit_split_raw"
    RAW_ARGS=(--raw)
    PARQUET="_raw"
fi
export PYSEIZURE_NPROC="${NPROC}"
export PYTHONPATH=/app${PYTHONPATH:+:${PYTHONPATH}}

echo "=== PySeizure stage=${STAGE} patients=${PATIENTS} nproc=${NPROC} ==="
echo "    results: ${RESULTS}"
cd /app
mkdir -p "${RESULTS}"

# writable copy of the seizure recordings (labels get written into them),
# symlinks for the others
stage_data() {
    local patients="$1" p f name
    for p in ${patients}; do
        [ -d "${RAW_SRC}/${p}" ] || { echo "no ${RAW_SRC}/${p}"; exit 1; }
        mkdir -p "${DATA}/${p}"
        for f in "${RAW_SRC}/${p}"/*; do
            name=$(basename "${f}")
            [ -e "${DATA}/${p}/${name}" ] && continue
            if [[ "${name}" == *.edf && ! -e "${f}.seizures" ]]; then
                ln -s "${f}" "${DATA}/${p}/${name}"
            else
                cp "${f}" "${DATA}/${p}/${name}"
                chmod u+w "${DATA}/${p}/${name}"
            fi
        done
    done
}

case "${STAGE}" in
  extract)
    if [ "${PATIENTS}" = "all" ]; then
        PATIENTS=$(cd "${RAW_SRC}" && ls -d chb[0-9][0-9] | tr '\n' ' ')
    fi
    stage_data "${PATIENTS}"
    # labels are written once per patient
    EMBED=""
    for p in ${PATIENTS}; do
        [ -e "${DATA}/${p}/.annotations_embedded" ] || EMBED="--embed-annotations"
    done
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python scripts/chbmit_pipeline.py --stage extract ${EMBED} ${RAW_ARGS[@]+"${RAW_ARGS[@]}"} \
        --root "${DATA}" --workdir "${RESULTS}" --patients "${PATIENTS}"
    # recordings without the 18 pairs are skipped (chb12_27/28/29)
    total=0; missing=0
    for p in ${PATIENTS}; do
        for f in "${DATA}/${p}"/*.edf; do
            total=$((total + 1))
            ls "${f%.edf}"*${PARQUET}*.parquet >/dev/null 2>&1 || {
                echo "no parquet for ${f}"; missing=$((missing + 1)); }
        done
    done
    echo "extracted $((total - missing)) of ${total} recordings"
    [ "${missing}" -lt "${total}" ] || { echo "nothing extracted"; exit 1; }
    for p in ${PATIENTS}; do
        ls "${DATA}/${p}"/*${PARQUET}*.parquet >/dev/null 2>&1 && touch "${DATA}/${p}/.annotations_embedded"
    done
    ;;

  split)
    python scripts/chbmit_pipeline.py --stage split ${RAW_ARGS[@]+"${RAW_ARGS[@]}"} \
        --src "${DATA}" --root "${SPLIT}" --workdir "${RESULTS}"
    ;;

  train)
    # --resume: a resubmitted job continues where the previous one stopped
    MODEL_ARGS=()
    [ -n "${MODELS}" ] && MODEL_ARGS=(--models "${MODELS}")
    python scripts/chbmit_pipeline.py --stage train --resume ${RAW_ARGS[@]+"${RAW_ARGS[@]}"} ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} \
        --root "${SPLIT}" --workdir "${RESULTS}"
    ;;

  szcore)
    # one szcore_predict.py per recording, NPROC at a time; recordings with
    # a TSV are skipped, so a stopped job can be resubmitted
    DATASET="${PATIENTS}"
    BIDS="${SZCORE_BIDS:-/ro/szcore/bids}/${DATASET}"
    MODELS_DIR="${SZCORE_MODELS:-${RESULTS}/szcore/models}"
    OUT="${RESULTS}/szcore/${DATASET}/${SZCORE_TAG:-default}"
    [ -d "${BIDS}" ] || { echo "no dataset folder ${BIDS}"; exit 1; }
    [ -f "${MODELS_DIR}/normaliser_calc_chbmit.joblib" ] || {
        echo "no models in ${MODELS_DIR}: copy them there first"; exit 1; }
    mkdir -p "${OUT}/hyp"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    # SZCORE_REUSE=TAG: reuse the probabilities saved in that run
    SZ_REUSE=""
    [ -n "${SZCORE_REUSE:-}" ] && SZ_REUSE="${RESULTS}/szcore/${DATASET}/${SZCORE_REUSE}/hyp"
    export SZ_BIDS="${BIDS}" SZ_OUT="${OUT}/hyp" SZ_MODELS="${MODELS_DIR}" \
        SZ_VOTE="${SZCORE_VOTE:-LR,XGB,MLP}" SZ_REUSE
    total=$(find "${BIDS}" -name "*_eeg.edf" | wc -l)
    if [ "${SZCORE_SHARD:-}" = "score" ]; then
        done_n=$(find "${OUT}/hyp" -name "*_events.tsv" | wc -l)
        echo "SzCORE ${DATASET}: scoring only, ${done_n} of ${total} recordings predicted"
        python scripts/szcore_evaluate.py "${BIDS}" "${OUT}/hyp" "${OUT}/${DATASET}.json"
        [ "${done_n}" -eq "${total}" ] || echo "WARNING: incomplete: missing recordings count as no detection"
        echo "=== Done ==="; exit 0
    fi
    # SZCORE_SHARD=i/n: every n-th recording by size, n jobs share OUT
    SHARD="${SZCORE_SHARD:-1/1}"
    SHARD_I="${SHARD%/*}"; SHARD_N="${SHARD#*/}"
    [ "${SHARD_I}" -ge 1 ] && [ "${SHARD_I}" -le "${SHARD_N}" ] || {
        echo "bad SZCORE_SHARD=${SHARD} (expected i/n)"; exit 1; }
    echo "SzCORE ${DATASET}: ${total} recordings, shard ${SHARD}, ${NPROC} at a time -> ${OUT}"
    echo "models: ${SZ_VOTE}${SZ_REUSE:+ (reusing ${SZ_REUSE})}"
    predict_one() {
        local edf="$1" rel tsv
        rel="${edf#"${SZ_BIDS}"/}"
        tsv="${SZ_OUT}/${rel%_eeg.edf}_events.tsv"
        [ -f "${tsv}" ] && return 0
        mkdir -p "$(dirname "${tsv}")"
        python scripts/szcore_predict.py "${edf}" "${tsv}" \
            --models-dir "${SZ_MODELS}" --nproc 1 --save-probs \
            --models "${SZ_VOTE}" \
            ${SZ_REUSE:+--reuse-probs "${SZ_REUSE}/${rel%_eeg.edf}_events.tsv.npz"} \
            > "${tsv%.tsv}.log" 2>&1 \
            && tail -1 "${tsv%.tsv}.log" \
            || echo "FAILED: ${edf} (see ${tsv%.tsv}.log)"
    }
    export -f predict_one
    mkdir -p "${HOME}/.mne"          # parallel MNE imports race to create it
    # biggest files first
    python -c 'import glob, os, sys; f = glob.glob(sys.argv[1] + "/**/*_eeg.edf", recursive=True); f.sort(key=lambda x: (-os.path.getsize(x), x)); i, n = int(sys.argv[2]), int(sys.argv[3]); print("\n".join(f[i - 1::n]))' "${BIDS}" "${SHARD_I}" "${SHARD_N}" \
        | xargs -P "${NPROC}" -I {} bash -c 'predict_one "$@"' _ {}
    done_n=$(find "${OUT}/hyp" -name "*_events.tsv" | wc -l)
    echo "predicted ${done_n} of ${total} recordings (all shards together)"
    if [ "${SHARD_N}" -gt 1 ] && [ "${done_n}" -lt "${total}" ]; then
        echo "other shards still running (or failed): not scoring yet."
        echo "once all have finished, score with SHARD=score."
    else
        python scripts/szcore_evaluate.py "${BIDS}" "${OUT}/hyp" \
            "${OUT}/${DATASET}.json"
        [ "${done_n}" -eq "${total}" ] || echo "WARNING: incomplete: missing recordings count as no detection"
    fi
    ;;

  rescore)
    # scores each model and vote from the saved probabilities
    DATASET="${PATIENTS}"
    BIDS="${SZCORE_BIDS:-/ro/szcore/bids}/${DATASET}"
    OUT="${RESULTS}/szcore/${DATASET}/${SZCORE_TAG:-default}"
    [ -d "${OUT}/hyp" ] || { echo "no ${OUT}/hyp: run the szcore stage first"; exit 1; }
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python scripts/szcore_rescore.py "${BIDS}" "${OUT}/hyp" "${OUT}/rescore" \
        --nproc "${NPROC}"
    ;;

  gpucheck)
    # GPU visible to torch? also records the image's package versions
    pip list --format=freeze > "${RESULTS}/requirements-image-${IMAGE_TAG:-unknown}.lock.txt"
    nvidia-smi || echo "nvidia-smi not available"
    python -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'available:', torch.cuda.is_available()); x = torch.randn(256, 18, 256, device='cuda' if torch.cuda.is_available() else 'cpu'); print('matmul ok on', x.device, float((x @ x.transpose(1, 2)).mean()))"
    ;;

  *)
    echo "unknown stage: ${STAGE}"; exit 1 ;;
esac

echo "=== Done ==="
