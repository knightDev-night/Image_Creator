"""Sampler switching keeps the model's noise schedule and drops another sampler's own settings."""

from image_creator.providers.diffusers_generator import sampler_config

DEIS = {"_class_name": "DEISMultistepScheduler", "algorithm_type": "deis", "solver_type": "logrho",
        "solver_order": 2, "lower_order_final": True, "beta_start": 0.00085, "beta_end": 0.012,
        "beta_schedule": "scaled_linear", "num_train_timesteps": 1000, "prediction_type": "epsilon",
        "steps_offset": 1, "set_alpha_to_one": False, "clip_sample": False, "trained_betas": None}


def test_sampler_config_keeps_schedule_only():
    cfg = sampler_config(DEIS)
    assert "algorithm_type" not in cfg and "solver_type" not in cfg and "_class_name" not in cfg
    assert cfg["beta_schedule"] == "scaled_linear" and cfg["steps_offset"] == 1
    assert cfg["prediction_type"] == "epsilon" and cfg["trained_betas"] is None
