# ─── PySeizure – RCP CaaS (CUDA 12) ──────────────────────────────────────────
# Base: official PyTorch image, torch 2.1.2 + CUDA 12.1 + cuDNN 8,
# Python 3.10 (conda). The image of the results is pyseizure:v14.
#   docker build --platform linux/amd64 -t <registry>/pyseizure:<tag> .
FROM --platform=linux/amd64 pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime


# ─── OS deps ─────────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libsndfile1 \
        git \
    && rm -rf /var/lib/apt/lists/*

# ─── Python deps: the exact versions of the image used for the results ──────
# requirements.txt = every package the v14 image added to the base image,
# pinned (RAPIDS from NVIDIA's index; timescoring and szcore-evaluation from
# GitHub at fixed commits). --no-deps: the list is complete, and pip must not
# upgrade anything the base image provides (NumPy 1 for torch 2.1.2).
WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --no-deps --timeout 120 --retries 10 \
        --extra-index-url https://pypi.nvidia.com \
        -r /tmp/requirements.txt \
    && python -c "import epilepsy2bids.eeg, epilepsy2bids.annotations, timescoring.scoring, szcore_evaluation.evaluate; print('szcore OK')"

# Fail the build (not the cluster job) if a later install broke NumPy/torch.
RUN python -c "import numpy, torch; assert numpy.__version__ < '2', numpy.__version__; torch.from_numpy(numpy.zeros(1)); print('numpy', numpy.__version__, 'torch', torch.__version__, 'OK')"

# ─── PySeizure source ─────────────────────────────────────────────────────────
COPY pyseizure/ /app/pyseizure/
COPY scripts/   /app/scripts/

# Make pyseizure importable without a setup.py
ENV PYTHONPATH=/app

# ─── Default command ──────────────────────────────────────────────────────────
# No ENTRYPOINT: the command after "--" in runai submit runs as is, e.g.
#   -- bash scripts/run_extract.sh extract chb01 <results folder> 16
# (with ENTRYPOINT ["bash", "-c"] the script's arguments were silently lost.)
CMD ["python", "scripts/chbmit_pipeline.py", "--help"]
