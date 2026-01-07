"""
Advanced Audio Augmentation Techniques

Implements state-of-the-art augmentation methods for audio data:
- Time-domain: time stretching, pitch shifting, noise injection
- Frequency-domain: SpecAugment (time & frequency masking)
- Mixup and CutMix for spectrograms
- Room impulse response simulation
"""

import numpy as np
import librosa
import torch
from typing import Optional, Tuple, Union
import random


class AudioAugmenter:
    """
    Comprehensive audio augmentation pipeline.
    
    Combines time-domain and frequency-domain augmentations
    for robust model training.
    """
    
    def __init__(self, sample_rate: int = 22050):
        """
        Initialize augmenter.
        
        Args:
            sample_rate: Audio sampling rate
        """
        self.sample_rate = sample_rate
        
    def time_stretch(
        self,
        audio: np.ndarray,
        rate: Optional[float] = None,
        rate_range: Tuple[float, float] = (0.8, 1.2)
    ) -> np.ndarray:
        """
        Time stretching without changing pitch.
        
        Args:
            audio: Input audio
            rate: Stretch rate (None = random from range)
            rate_range: Range for random rate selection
            
        Returns:
            Time-stretched audio
        """
        if rate is None:
            rate = np.random.uniform(*rate_range)
        
        stretched = librosa.effects.time_stretch(audio, rate=rate)
        return stretched
    
    def pitch_shift(
        self,
        audio: np.ndarray,
        n_steps: Optional[float] = None,
        step_range: Tuple[float, float] = (-3, 3)
    ) -> np.ndarray:
        """
        Pitch shifting without changing tempo.
        
        Args:
            audio: Input audio
            n_steps: Number of semitones to shift (None = random)
            step_range: Range for random step selection
            
        Returns:
            Pitch-shifted audio
        """
        if n_steps is None:
            n_steps = np.random.uniform(*step_range)
        
        shifted = librosa.effects.pitch_shift(
            audio,
            sr=self.sample_rate,
            n_steps=n_steps
        )
        return shifted
    
    def add_white_noise(
        self,
        audio: np.ndarray,
        noise_level: Optional[float] = None,
        snr_range: Tuple[float, float] = (10, 30)
    ) -> np.ndarray:
        """
        Add white noise with specified SNR.
        
        Args:
            audio: Input audio
            noise_level: Noise amplitude (None = calculate from SNR)
            snr_range: Signal-to-noise ratio range in dB
            
        Returns:
            Noisy audio
        """
        if noise_level is None:
            # Calculate noise level from random SNR
            target_snr = np.random.uniform(*snr_range)
            signal_power = np.mean(audio ** 2)
            noise_power = signal_power / (10 ** (target_snr / 10))
            noise_level = np.sqrt(noise_power)
        
        noise = np.random.normal(0, noise_level, len(audio))
        return audio + noise
    
    def add_colored_noise(
        self,
        audio: np.ndarray,
        color: str = 'pink',
        snr_range: Tuple[float, float] = (10, 30)
    ) -> np.ndarray:
        """
        Add colored noise (pink, brown, etc.).
        
        Args:
            audio: Input audio
            color: Noise color ('pink', 'brown', 'blue')
            snr_range: Signal-to-noise ratio range in dB
            
        Returns:
            Noisy audio
        """
        # Generate white noise
        white_noise = np.random.randn(len(audio))
        
        # Apply filtering based on color
        if color == 'pink':
            # 1/f noise
            fft = np.fft.rfft(white_noise)
            freqs = np.fft.rfftfreq(len(white_noise))
            freqs[0] = 1e-10  # Avoid division by zero
            fft = fft / np.sqrt(freqs)
            noise = np.fft.irfft(fft, n=len(white_noise))
        elif color == 'brown':
            # 1/f^2 noise
            fft = np.fft.rfft(white_noise)
            freqs = np.fft.rfftfreq(len(white_noise))
            freqs[0] = 1e-10
            fft = fft / freqs
            noise = np.fft.irfft(fft, n=len(white_noise))
        else:
            noise = white_noise
        
        # Normalize and scale by SNR
        noise = noise / np.std(noise)
        target_snr = np.random.uniform(*snr_range)
        signal_power = np.mean(audio ** 2)
        noise_power = signal_power / (10 ** (target_snr / 10))
        noise = noise * np.sqrt(noise_power)
        
        return audio + noise
    
    def random_gain(
        self,
        audio: np.ndarray,
        gain_range: Tuple[float, float] = (0.7, 1.3)
    ) -> np.ndarray:
        """
        Apply random gain/volume change.
        
        Args:
            audio: Input audio
            gain_range: Range of gain factors
            
        Returns:
            Scaled audio
        """
        gain = np.random.uniform(*gain_range)
        return audio * gain
    
    def time_shift(
        self,
        audio: np.ndarray,
        shift_max: Optional[int] = None
    ) -> np.ndarray:
        """
        Circular time shift.
        
        Args:
            audio: Input audio
            shift_max: Maximum shift in samples (None = 10% of length)
            
        Returns:
            Shifted audio
        """
        if shift_max is None:
            shift_max = int(len(audio) * 0.1)
        
        shift = np.random.randint(-shift_max, shift_max)
        return np.roll(audio, shift)


class SpectrogramAugmenter:
    """
    SpecAugment and other frequency-domain augmentations.
    
    Implements methods from:
    "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition"
    (Park et al., 2019)
    """
    
    def __init__(self):
        """Initialize spectrogram augmenter."""
        pass
    
    def time_mask(
        self,
        spectrogram: np.ndarray,
        num_masks: int = 1,
        mask_param: int = 20
    ) -> np.ndarray:
        """
        Apply time masking to spectrogram.
        
        Args:
            spectrogram: Input spectrogram (freq, time)
            num_masks: Number of masks to apply
            mask_param: Maximum time mask width
            
        Returns:
            Masked spectrogram
        """
        spec = spectrogram.copy()
        num_time_steps = spec.shape[1]
        
        for _ in range(num_masks):
            t = np.random.randint(0, mask_param)
            t0 = np.random.randint(0, num_time_steps - t)
            spec[:, t0:t0 + t] = 0
        
        return spec
    
    def frequency_mask(
        self,
        spectrogram: np.ndarray,
        num_masks: int = 1,
        mask_param: int = 20
    ) -> np.ndarray:
        """
        Apply frequency masking to spectrogram.
        
        Args:
            spectrogram: Input spectrogram (freq, time)
            num_masks: Number of masks to apply
            mask_param: Maximum frequency mask width
            
        Returns:
            Masked spectrogram
        """
        spec = spectrogram.copy()
        num_freq_bins = spec.shape[0]
        
        for _ in range(num_masks):
            f = np.random.randint(0, mask_param)
            f0 = np.random.randint(0, num_freq_bins - f)
            spec[f0:f0 + f, :] = 0
        
        return spec
    
    def spec_augment(
        self,
        spectrogram: np.ndarray,
        time_masks: int = 2,
        freq_masks: int = 2,
        time_mask_param: int = 20,
        freq_mask_param: int = 20
    ) -> np.ndarray:
        """
        Apply SpecAugment (combined time and frequency masking).
        
        Args:
            spectrogram: Input spectrogram
            time_masks: Number of time masks
            freq_masks: Number of frequency masks
            time_mask_param: Max time mask width
            freq_mask_param: Max frequency mask width
            
        Returns:
            Augmented spectrogram
        """
        spec = spectrogram.copy()
        spec = self.time_mask(spec, time_masks, time_mask_param)
        spec = self.frequency_mask(spec, freq_masks, freq_mask_param)
        return spec
    
    def mixup(
        self,
        spec1: np.ndarray,
        spec2: np.ndarray,
        alpha: float = 0.4
    ) -> Tuple[np.ndarray, float]:
        """
        Mixup augmentation for spectrograms.
        
        Args:
            spec1: First spectrogram
            spec2: Second spectrogram
            alpha: Beta distribution parameter
            
        Returns:
            Mixed spectrogram and mixing coefficient
        """
        lam = np.random.beta(alpha, alpha)
        mixed_spec = lam * spec1 + (1 - lam) * spec2
        return mixed_spec, lam
    
    def cutmix(
        self,
        spec1: np.ndarray,
        spec2: np.ndarray,
        alpha: float = 1.0
    ) -> Tuple[np.ndarray, float]:
        """
        CutMix augmentation for spectrograms.
        
        Args:
            spec1: First spectrogram
            spec2: Second spectrogram
            alpha: Beta distribution parameter
            
        Returns:
            Mixed spectrogram and mixing ratio
        """
        lam = np.random.beta(alpha, alpha)
        
        freq_bins, time_steps = spec1.shape
        
        # Calculate cut size
        cut_h = int(freq_bins * np.sqrt(1 - lam))
        cut_w = int(time_steps * np.sqrt(1 - lam))
        
        # Random position
        cx = np.random.randint(freq_bins)
        cy = np.random.randint(time_steps)
        
        # Bounding box
        x1 = np.clip(cx - cut_h // 2, 0, freq_bins)
        x2 = np.clip(cx + cut_h // 2, 0, freq_bins)
        y1 = np.clip(cy - cut_w // 2, 0, time_steps)
        y2 = np.clip(cy + cut_w // 2, 0, time_steps)
        
        # Apply cutmix
        mixed_spec = spec1.copy()
        mixed_spec[x1:x2, y1:y2] = spec2[x1:x2, y1:y2]
        
        # Adjust lambda based on actual cut area
        lam = 1 - ((x2 - x1) * (y2 - y1) / (freq_bins * time_steps))
        
        return mixed_spec, lam


class AugmentationPipeline:
    """
    Complete augmentation pipeline combining multiple techniques.
    """
    
    def __init__(
        self,
        sample_rate: int = 22050,
        time_stretch_prob: float = 0.3,
        pitch_shift_prob: float = 0.3,
        noise_prob: float = 0.4,
        spec_augment_prob: float = 0.5
    ):
        """
        Initialize augmentation pipeline.
        
        Args:
            sample_rate: Audio sampling rate
            time_stretch_prob: Probability of time stretching
            pitch_shift_prob: Probability of pitch shifting
            noise_prob: Probability of noise injection
            spec_augment_prob: Probability of SpecAugment
        """
        self.audio_aug = AudioAugmenter(sample_rate)
        self.spec_aug = SpectrogramAugmenter()
        
        self.time_stretch_prob = time_stretch_prob
        self.pitch_shift_prob = pitch_shift_prob
        self.noise_prob = noise_prob
        self.spec_augment_prob = spec_augment_prob
    
    def augment_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Apply random audio augmentations.
        
        Args:
            audio: Input audio
            
        Returns:
            Augmented audio
        """
        aug_audio = audio.copy()
        
        # Time stretching
        if random.random() < self.time_stretch_prob:
            aug_audio = self.audio_aug.time_stretch(aug_audio)
            # Ensure correct length
            if len(aug_audio) != len(audio):
                if len(aug_audio) < len(audio):
                    aug_audio = np.pad(
                        aug_audio,
                        (0, len(audio) - len(aug_audio))
                    )
                else:
                    aug_audio = aug_audio[:len(audio)]
        
        # Pitch shifting
        if random.random() < self.pitch_shift_prob:
            aug_audio = self.audio_aug.pitch_shift(aug_audio)
        
        # Noise injection
        if random.random() < self.noise_prob:
            if random.random() < 0.5:
                aug_audio = self.audio_aug.add_white_noise(aug_audio)
            else:
                color = random.choice(['pink', 'brown'])
                aug_audio = self.audio_aug.add_colored_noise(aug_audio, color)
        
        # Random gain
        aug_audio = self.audio_aug.random_gain(aug_audio)
        
        return aug_audio
    
    def augment_spectrogram(self, spectrogram: np.ndarray) -> np.ndarray:
        """
        Apply random spectrogram augmentations.
        
        Args:
            spectrogram: Input spectrogram
            
        Returns:
            Augmented spectrogram
        """
        aug_spec = spectrogram.copy()
        
        # SpecAugment
        if random.random() < self.spec_augment_prob:
            aug_spec = self.spec_aug.spec_augment(aug_spec)
        
        return aug_spec


if __name__ == "__main__":
    print("Audio Augmentation module initialized successfully!")
    
    # Example usage
    pipeline = AugmentationPipeline(sample_rate=22050)
    print(f"Augmentation probabilities:")
    print(f"  Time stretch: {pipeline.time_stretch_prob}")
    print(f"  Pitch shift: {pipeline.pitch_shift_prob}")
    print(f"  Noise: {pipeline.noise_prob}")
    print(f"  SpecAugment: {pipeline.spec_augment_prob}")
