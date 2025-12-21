#Reference: https://github.com/musikalkemist/audioDataAugmentationTutorial/blob/main/3/dataaugmentation.py
import random
import librosa
import numpy as np
import soundfile as sf

#from helper import _plot_signal_and_augmented_signal


def add_white_noise(signal, noise_percentage_factor):
    noise = np.random.normal(0, signal.std(), signal.size)
    augmented_signal = signal + noise * noise_percentage_factor
    return augmented_signal

#adds small random noise to audio , simulates recording conditions (mic noise ,background sound)
#makes model less sensitive to perfect audio
#chose this one as it does not change the music but helps the model leanr better 


def time_stretch(signal, time_stretch_rate):
    """Time stretching implemented with librosa:
    https://librosa.org/doc/main/generated/librosa.effects.time_stretch.html
    Stretch rate. If rate > 1, then the signal is sped up. If rate < 1, then the signal is slowed down.
    """
    return librosa.effects.time_stretch(y=signal, rate=time_stretch_rate)
    #speeds up or slows down audio a bit, does not change ptich
    #chose this one as it changes the tempo of the music but keeps it sounding natural
    #and helps the model learn that genre does not depend on speed 
    #Chosen augmentations: white noise addition and time stretching.
def pitch_scale(signal, sr, num_semitones):
    """Pitch scaling implemented with librosa:
    https://librosa.org/doc/main/generated/librosa.effects.pitch_shift.html?highlight=pitch%20shift#librosa.effects.pitch_shift
    """
    return librosa.effects.pitch_shift(y=signal, sr=sr, n_steps=num_semitones)
#not chosen as changing pitch can alter musical characteristics that are inportant for genre recognition

def random_gain(signal, min_factor=0.1, max_factor=0.12):
    gain_rate = random.uniform(min_factor, max_factor)
    augmented_signal = signal * gain_rate
    return augmented_signal


def invert_polarity(signal):
    return signal * -1


#if __name__ == "__main__":
 #   signal, sr = librosa.load("scale.wav")
  #  signal = add_white_noise(signal,0.5 )
   # augmented_signal = time_stretch(signal,2)
    #augmented_signal = pitch_scale(signal,sr,4)
    #augmented_signal = random_gain(signal)
    #augmented_signal = invert_polarity(signal)

    #sf.write("augmented_audio.wav", augmented_signal, sr)
    #_plot_signal_and_augmented_signal(signal, augmented_signal, sr)
