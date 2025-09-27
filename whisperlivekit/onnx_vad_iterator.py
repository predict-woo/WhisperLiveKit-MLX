import numpy as np
import onnxruntime

class OnnxVADIterator:
    """
    This class is an ONNX-based implementation of the Silero VAD model,
    replicating the functionality of the original PyTorch-based VADIterator
    and FixedVADIterator. It manages the model's state and processes audio
    streams to detect speech segments.
    """
    def __init__(
        self,
        session: onnxruntime.InferenceSession,
        threshold: float = 0.5,
        sampling_rate: int = 16000,
        min_silence_duration_ms: int = 100,
        speech_pad_ms: int = 30,
        window_size_ms: int = 32, # Corresponds to 512 samples at 16kHz
    ):
        """
        Initializes the VAD iterator.

        Parameters
        ----------
        session : onnxruntime.InferenceSession
            An ONNX Runtime inference session for the Silero VAD model.
        threshold : float
            Speech threshold. Probabilities above this value are considered speech.
        sampling_rate : int
            Audio sampling rate. Must be 16000.
        min_silence_duration_ms : int
            Minimum duration of silence to treat as a break between speech segments.
        speech_pad_ms : int
            Padding on both sides of a speech segment.
        window_size_ms : int
            The duration of the audio window processed by the model at each step.
        """
        if sampling_rate != 16000:
            raise ValueError("Only 16000 sample rate is supported.")

        self.session = session
        self.threshold = threshold
        self.sampling_rate = sampling_rate

        self.sr_per_ms = sampling_rate / 1000
        self.window_size_samples = int(self.sr_per_ms * window_size_ms)
        
        self.min_silence_samples = self.sr_per_ms * min_silence_duration_ms
        self.speech_pad_samples = self.sr_per_ms * speech_pad_ms
        
        self.reset_states()

    def reset_states(self):
        """
        Resets the internal state of the iterator.
        """
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self.triggered = False
        self.temp_end = 0
        self.current_sample = 0
        self.buffer = np.array([], dtype=np.float32)

    def __call__(self, x: np.ndarray, return_seconds=False):
        """
        Processes a chunk of audio and returns speech start/end timestamps.

        Parameters
        ----------
        x : np.ndarray
            A numpy array containing the audio waveform.
        return_seconds : bool
            Whether to return timestamps in seconds instead of samples.

        Returns
        -------
        dict or None
            A dictionary with 'start' or 'end' keys if a speech boundary
            is detected, otherwise None.
        """
        self.buffer = np.append(self.buffer, x)
        
        ret = None
        while len(self.buffer) >= self.window_size_samples:
            chunk = self.buffer[:self.window_size_samples]
            self.buffer = self.buffer[self.window_size_samples:]
            
            r = self._process_chunk(chunk, return_seconds=return_seconds)
            
            if ret is None:
                ret = r
            elif r is not None:
                if "end" in r:
                    ret["end"] = r["end"]
                if "start" in r and "end" in ret:
                    del ret["end"]
        
        return ret if ret != {} else None

    def _process_chunk(self, x: np.ndarray, return_seconds=False):
        self.current_sample += self.window_size_samples

        sr_arr = np.array([self.sampling_rate], dtype=np.int64)
        
        ort_inputs = {
            'input': x[np.newaxis, :],
            'state': self._state,
            'sr': sr_arr
        }
        ort_outs = self.session.run(None, ort_inputs)
        speech_prob, self._state = ort_outs[0][0][0], ort_outs[1]

        if (speech_prob >= self.threshold) and self.temp_end:
            self.temp_end = 0

        if (speech_prob >= self.threshold) and not self.triggered:
            self.triggered = True
            speech_start = self.current_sample - self.speech_pad_samples
            return {
                "start": (
                    int(speech_start)
                    if not return_seconds
                    else round(speech_start / self.sampling_rate, 1)
                )
            }

        if (speech_prob < self.threshold - 0.15) and self.triggered:
            if not self.temp_end:
                self.temp_end = self.current_sample
            if self.current_sample - self.temp_end < self.min_silence_samples:
                return None
            else:
                speech_end = self.temp_end + self.speech_pad_samples
                self.temp_end = 0
                self.triggered = False
                return {
                    "end": (
                        int(speech_end)
                        if not return_seconds
                        else round(speech_end / self.sampling_rate, 1)
                    )
                }

        return None

