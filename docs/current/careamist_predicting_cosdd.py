#!/usr/bin/env python
import shutil
from pathlib import Path

import numpy as np

from careamics.careamist import CAREamist
from careamics.config import create_advanced_cosdd_config

root = Path(__file__).parent / "temp_data_cosdd"
root.mkdir(exist_ok=True)

# create a configuration
config = create_advanced_cosdd_config(
    experiment_name="cosdd",
    data_type="array",
    axes="YX",
    patch_size=[64, 64],
    batch_size=1,
    num_epochs=1,
    num_steps=1,
    n_val_patches=1,
    noise_direction="x",
    model_params={
        "s_code_channels": 8,
        "n_layers": 2,
        "checkpointed": False,
    },
    n_grad_batches=1,
    num_workers=0,
    trainer_params={
        "accelerator": "cpu",
        "devices": 1,
        "num_sanity_val_steps": 0,
    },
)

train_data = np.random.randint(0, 255, (64, 64)).astype(np.float32)
pred_data = train_data

careamist = CAREamist(config, work_dir=root)
careamist.train(train_data=train_data, val_data=train_data)

# %%
# --8<-- [start:pred_cosdd]
predictions, sources = careamist.predict(
    pred_data=pred_data,
)
# --8<-- [end:pred_cosdd]

# %%
# --8<-- [start:pred_cosdd_samples]
predictions, stds, sources = careamist.predict(
    pred_data=pred_data,
    n_predictions=2,
)
# --8<-- [end:pred_cosdd_samples]

# delete root
shutil.rmtree(root)
