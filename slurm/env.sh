# Source from every job: scratch-based caches, offline mode, venv.
export SCRATCH_DIR=${SCRATCH_DIR:-$HOME/scratch}
export PIP_CACHE_DIR=$SCRATCH_DIR/pip_cache
export HF_HOME=$SCRATCH_DIR/hf
export CACHE_DIR=$SCRATCH_DIR/hw4_cache
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export ALIGN_JSON=${ALIGN_JSON:-$SCRATCH_DIR/llava_cc3m/chat.json}
export ALIGN_IMAGES=${ALIGN_IMAGES:-$SCRATCH_DIR/llava_cc3m/images}
source ${VENV:-$SCRATCH_DIR/hw4_venv}/bin/activate
mkdir -p logs results runs
