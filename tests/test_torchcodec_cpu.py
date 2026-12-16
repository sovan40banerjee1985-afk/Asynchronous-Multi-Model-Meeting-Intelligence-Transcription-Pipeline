"""Regression coverage for CPU-only Pyannote audio decoding."""

import tempfile
import unittest
import wave
from pathlib import Path

try:
    from torchcodec.decoders import AudioDecoder
except ModuleNotFoundError:
    AudioDecoder = None


class CpuTorchCodecTests(unittest.TestCase):
    def test_cpu_torchcodec_decodes_wav(self):
        if AudioDecoder is None:
            self.skipTest("torchcodec is only installed in the CPU worker environment")

        sample_rate = 16_000
        sample_count = sample_rate // 10
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "silence.wav"
            with wave.open(str(wav_path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes(b"\x00\x00" * sample_count)

            samples = AudioDecoder(str(wav_path)).get_all_samples()

        self.assertEqual(samples.sample_rate, sample_rate)
        self.assertEqual(tuple(samples.data.shape), (1, sample_count))


if __name__ == "__main__":
    unittest.main()
