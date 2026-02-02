import numpy as np
import tensorflow as tf
import librosa
import numba

print("--- Environment Check ---")
print(f"NumPy version:      {np.__version__}")
print(f"TensorFlow version: {tf.__version__}")
print(f"Librosa version:    {librosa.__version__}")
print(f"Numba version:      {numba.__version__}")

# Test audio processing capability
try:
    # Generate a dummy 1-second audio signal (16kHz)
    y = np.random.uniform(-1, 1, 16000)
    # Compute Mel Spectrogram (this tests librosa, numpy, and numba together)
    S = librosa.feature.melspectrogram(y=y, sr=16000, n_mels=64)
    print("\n✅ SUCCESS: Librosa and Numba are working correctly!")
except Exception as e:
    print(f"\n❌ ERROR: Librosa test failed: {e}")

# Test TensorFlow health
try:
    _ = tf.constant([1.0])
    print("✅ SUCCESS: TensorFlow is still working correctly!")
except Exception as e:
    print(f"❌ ERROR: TensorFlow is broken: {e}")