# code for the end-of-word detection based on the CIF model proposed in Simul-Whisper
# This is a simplified version for MLX that replicates the default behavior
# of the original implementation when no CIF model is provided.

def load_cif(cfg, n_audio_state, device):
    """cfg: AlignAttConfig, n_audio_state: int, device: str"""
    # In the original code, if cif_ckpt_path is not provided,
    # it sets always_fire=True (unless never_fire is True in config).
    # We replicate that default behavior here without torch/mlx dependencies.
    if cfg.never_fire:
        never_fire = True
        always_fire = False
    else:
        always_fire = True
        never_fire = False
        
    # Return None for the model part, as it's not used when always_fire is True.
    return None, always_fire, never_fire


def fire_at_boundary(chunked_encoder_feature, cif_linear):
    """
    This function would contain the MLX implementation of the CIF model inference.
    Since we are in "always_fire" mode by default, this function is not expected to be called.
    """
    # The original implementation would do torch-based calculations here.
    # As per instructions, we are implementing the non-CIF case, so this
    # function will not be called.
    pass