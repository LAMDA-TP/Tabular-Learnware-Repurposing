import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(ROOT_DIR, "ckpt")
RES_DIR = os.path.join(ROOT_DIR, "res")

SELF_TRAINING_DIR = os.path.join(RES_DIR, "self_training")
ALIGN_MODEL_CKPT_DIR = os.path.join(CKPT_DIR, "align_model")

for dir in [RES_DIR]:
    if not os.path.exists(dir):
        os.makedirs(dir)
