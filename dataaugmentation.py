#Reference: https://github.com/musikalkemist/audioDataAugmentationTutorial/blob/main/3/dataaugmentation.py
import random
import librosa
import numpy as np
import soundfile as sf

from helper import _plot_signal_and_augmented_signal


def add_white_noise(signal, noise_percentage_factor):
    noise = np.random.normal(0, signal.std(), signal.size)
    augmented_signal = signal + noise * noise_percentage_factor
    return augmented_signal


def time_stretch(signal, time_stretch_rate):
    """Time stretching implemented with librosa:
    https://librosa.org/doc/main/generated/librosa.effects.time_stretch.html
    Stretch rate. If rate > 1, then the signal is sped up. If rate < 1, then the signal is slowed down.
    """
    return librosa.effects.time_stretch(y=signal, rate=time_stretch_rate)


def pitch_scale(signal, sr, num_semitones):
    """Pitch scaling implemented with librosa:
    https://librosa.org/doc/main/generated/librosa.effects.pitch_shift.html?highlight=pitch%20shift#librosa.effects.pitch_shift
    """
    return librosa.effects.pitch_shift(y=signal, sr=sr, n_steps=num_semitones)


def random_gain(signal, min_factor=0.1, max_factor=0.12):
    gain_rate = random.uniform(min_factor, max_factor)
    augmented_signal = signal * gain_rate
    return augmented_signal


def invert_polarity(signal):
    return signal * -1


if __name__ == "__main__":
    signal, sr = librosa.load("scale.wav")
    signal = add_white_noise(signal,0.5 )
    augmented_signal = time_stretch(signal,2)
    augmented_signal = pitch_scale(signal,sr,4)
    augmented_signal = random_gain(signal)
    augmented_signal = invert_polarity(signal)

    sf.write("augmented_audio.wav", augmented_signal, sr)
    _plot_signal_and_augmented_signal(signal, augmented_signal, sr)
