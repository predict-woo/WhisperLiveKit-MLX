from .lightning_whisper_mlx.decoding import Inference
import mlx.core as mx
from mlx.utils import tree_map

# extention of PyTorchInference for beam search
class BeamMLXInference(Inference):
    def __init__(self, model, initial_token_length):
        super().__init__(model, initial_token_length)
        self.cross_qk_cache = []

    def rearrange_kv_cache(self, source_indices):
        # This is handled by the base class in lightning_whisper_mlx
        super().rearrange_kv_cache(source_indices)

    def logits(self, tokens: mx.array, audio_features: mx.array) -> mx.array:
        logits, self.kv_cache, cross_qk = self.model.decoder(tokens, audio_features, kv_cache=self.kv_cache)
        
        # KEY FIX: Evaluate and detach the KV cache to prevent graph retention
        if self.kv_cache is not None:
            mx.eval(self.kv_cache)
            self.kv_cache = tree_map(lambda x: mx.array(x), self.kv_cache)

        self.cross_qk_cache = cross_qk
        return logits