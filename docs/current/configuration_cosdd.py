#!/usr/bin/env python

# %%
# --8<-- [start:config_cosdd]
from careamics.config import create_cosdd_config

# create a configuration
config = create_cosdd_config(
    experiment_name="cosdd_training",
    data_type="array",
    axes="SYX",
    patch_size=[256, 256],
    noise_direction="x",  # (1)!
)
# --8<-- [end:config_cosdd]

# %%
# --8<-- [start:adv_config_cosdd]
from careamics.config import create_advanced_cosdd_config

# create a configuration
config = create_advanced_cosdd_config(
    experiment_name="cosdd_training",
    data_type="array",
    axes="SYX",
    patch_size=[256, 256],
    noise_direction="x",
    model_params={  # (1)!
        "s_code_channels": 64,
        "n_layers": 8,
        "n_gaussians": 3,
        "checkpointed": True,
    },
    n_grad_batches=4,  # (2)!
    trainer_params={"max_time": {"hours": 12}},  # (3)!
)
# --8<-- [end:adv_config_cosdd]
