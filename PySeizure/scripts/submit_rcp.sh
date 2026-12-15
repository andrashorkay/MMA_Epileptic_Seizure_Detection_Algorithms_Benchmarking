#!/usr/bin/env bash
# submits one stage as a runai job on EPFL RCP.
#   [RUN=full] [TAG=v15] [options] bash scripts/submit_rcp.sh STAGE [PATIENTS|DATASET]
# stages, in order: extract, split, train; then szcore and rescore per SzCORE
# dataset (gpucheck: tests the GPU).
# options: RAW=1 (deep models), GPU=1 [NODE_POOL=v100|a100-40g],
# MODELS=XGBOOST,MLP, CPUS, MEM, SHARD=i/n|score, SZCORE_VOTE, SZCORE_TAG,
# SZCORE_REUSE.
set -euo pipefail

GROUP="g02"
RUN="${RUN:-smoke-chb01}"            # results subfolder
TAG="${TAG:-v1}"                     # image tag: a new one for every rebuild
IMAGE="registry.rcp.epfl.ch/rcp-caas-cs-433-${GROUP}/pyseizure:${TAG}"
PROJECT="course-cs-433-plumart"
# same path inside the job as on the cluster's file browser
SCRATCH_MOUNT="/mnt/course-cs-433/rcp-caas-cs-433-${GROUP}/scratch-${GROUP}"
RESULTS="${SCRATCH_MOUNT}/pyseizure/${RUN}"

STAGE="${1:?usage: $0 STAGE [PATIENTS|DATASET]}"
PATIENTS="${2:-all}"
MODELS="${MODELS:-}"
RAW="${RAW:-0}"
SHARD="${SHARD:-}"

# job names must be unique
JOB_NAME="pyseizure-${RUN}-${STAGE}"
[ -n "${MODELS}" ] && JOB_NAME="${JOB_NAME}-$(echo "${MODELS}" | tr 'A-Z,_' 'a-z--')"
[ "${RAW}" = "1" ] && JOB_NAME="${JOB_NAME}-raw"
if [ "${PATIENTS}" != "all" ]; then
    set -- ${PATIENTS}
    JOB_NAME="${JOB_NAME}-${1}"
    [ $# -gt 1 ] && JOB_NAME="${JOB_NAME}-${!#}"
fi
[ -n "${SZCORE_TAG:-}" ] && [ "${SZCORE_TAG}" != "default" ] && \
    JOB_NAME="${JOB_NAME}-$(echo "${SZCORE_TAG}" | tr 'A-Z_' 'a-z-')"
[ -n "${SHARD}" ] && JOB_NAME="${JOB_NAME}-$(echo "${SHARD}" | tr '/' 'o')"

PVC_FLAGS=(
    --existing-pvc "claimname=course-cs-433-shared-ro,path=/ro"
    --existing-pvc "claimname=course-cs-433-scratch-${GROUP},path=${SCRATCH_MOUNT}"
)

# default CPUs and memory; lower them with CPUS / MEM if a job stays pending
case "${STAGE}" in
  extract)  NPROC=8; MEMORY=32G ;;
  split)    NPROC=2; MEMORY=4G ;;
  train)    NPROC=8; MEMORY=64G ;;
  szcore)   NPROC=8; MEMORY=48G ;;
  rescore)  NPROC=8; MEMORY=32G ;;
  gpucheck) NPROC=2; MEMORY=8G ;;
  *) echo "usage: $0 extract|split|train|szcore|rescore|gpucheck [PATIENTS|DATASET]"; exit 1 ;;
esac
NPROC="${CPUS:-${NPROC}}"
MEMORY="${MEM:-${MEMORY}}"
RES=(--cpu "${NPROC}" --memory "${MEMORY}")
if [ "${GPU:-0}" = "1" ]; then
    RES+=(--gpu 1)
    [ -n "${NODE_POOL:-}" ] && RES+=(--node-pools "${NODE_POOL}")
fi

echo "stage=${STAGE}  job=${JOB_NAME}  models=${MODELS:-all}  patients=${PATIENTS}  cpus=${NPROC}  memory=${MEMORY}  results=${RESULTS}"

# log file on scratch: runai deletes the logs of stopped jobs
LOG_DIR="${RESULTS}/logs"
# runai drops shell quoting: patients comma-separated, no models as "-"
INNER="bash scripts/run_extract.sh ${STAGE} $(echo ${PATIENTS} | tr ' ' ',') ${RESULTS} ${NPROC} ${MODELS:--}"
SZ_ENV=""
[ -n "${SZCORE_BIDS:-}" ] && SZ_ENV="${SZ_ENV} SZCORE_BIDS=${SZCORE_BIDS}"
[ -n "${SZCORE_MODELS:-}" ] && SZ_ENV="${SZ_ENV} SZCORE_MODELS=${SZCORE_MODELS}"
[ -n "${SZCORE_TAG:-}" ] && SZ_ENV="${SZ_ENV} SZCORE_TAG=${SZCORE_TAG}"
[ -n "${SZCORE_VOTE:-}" ] && SZ_ENV="${SZ_ENV} SZCORE_VOTE=${SZCORE_VOTE}"
[ -n "${SZCORE_REUSE:-}" ] && SZ_ENV="${SZ_ENV} SZCORE_REUSE=${SZCORE_REUSE}"
[ -n "${SHARD}" ] && SZ_ENV="${SZ_ENV} SZCORE_SHARD=${SHARD}"
# mkdir ~/.mne: parallel MNE imports race to create it
INNER="set -o pipefail; mkdir -p \$HOME/.mne; export PYTHONUNBUFFERED=1 RAW=${RAW} IMAGE_TAG=${TAG}${SZ_ENV}; mkdir -p ${LOG_DIR}; ${INNER} 2>&1 | tee ${LOG_DIR}/${JOB_NAME}-\$(date +%m%d-%H%M).log"

runai submit \
    --name     "${JOB_NAME}" \
    --project  "${PROJECT}" \
    --image    "${IMAGE}" \
    --interactive \
    --command \
    "${RES[@]}" \
    "${PVC_FLAGS[@]}" \
    -- bash -c "${INNER}"

echo ""
echo "runai logs ${JOB_NAME} -f"
echo "log file: ${LOG_DIR}/${JOB_NAME}-<date>.log"
echo "runai delete job ${JOB_NAME}"
