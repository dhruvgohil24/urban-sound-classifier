"""
Advanced Audio Preprocessing Pipeline for Urban Sound Classification

This module implements sophisticated audio feature extraction including:
- Multi-scale mel-spectrograms
- MFCCs with delta and delta-delta features
- Chromagrams for harmonic content
- Spectral contrast and rolloff
- Zero-crossing rate and RMS energy
"""

import numpy as np
import librosa
import soundfile as sf
from typing import Dict, Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')


class AudioPreprocessor:
    """
    Advanced audio preprocessing with multi-scale feature extraction.
    
    Features:
    - Robust audio loading with resampling
    - Noise gate and silence removal
    - Multi-scale mel-spectrogram computation
    - Comprehensive feature extraction
    - Normalization and standardization
    """
    
    def __init__(
        self,
        sample_rate: int = 22050,
        duration: float = 4.0,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        n_mfcc: int = 40,
        fmin: float = 0,
        fmax: Optional[float] = None,
        use_multi_scale: bool = True,
        mel_scales: List[int] = [64, 128, 256]
    ):
        """
        Initialize preprocessor with configuration.
        
        Args:
            sample_rate: Target sampling rate
            duration: Audio clip duration in seconds
            n_fft: FFT window size
            hop_length: Number of samples between successive frames
            n_mels: Number of mel bands
            n_mfcc: Number of MFCC coefficients
            fmin: Minimum frequency
            fmax: Maximum frequency (None = sr/2)
            use_multi_scale: Whether to compute multi-scale features
            mel_scales: List of mel band counts for multi-scale
        """
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.fmin = fmin
        self.fmax = fmax or sample_rate // 2
        self.use_multi_scale = use_multi_scale
        self.mel_scales = mel_scales
        
        self.target_length = int(sample_rate * duration)
        
    def load_audio(self, audio_path: str, offset: float = 0.0) -> np.ndarray:
        """
        Load and preprocess audio file.
        
        Args:
            audio_path: Path to audio file
            offset: Starting position in seconds
            
        Returns:
            Preprocessed audio waveform
        """
        # Load audio with librosa
        audio, sr = librosa.load(
            audio_path,
            sr=self.sample_rate,
            duration=self.duration,
            offset=offset,
            mono=True
        )
        
        # Pad or trim to target length
        audio = self._adjust_length(audio)
        
        # Remove DC offset
        audio = audio - np.mean(audio)
        
        # Apply noise gate
        audio = self._apply_noise_gate(audio)
        
        return audio
    
    def _adjust_length(self, audio: np.ndarray) -> np.ndarray:
        """Pad or trim audio to target length."""
        if len(audio) < self.target_length:
            # Pad with zeros
            pad_width = self.target_length - len(audio)
            audio = np.pad(audio, (0, pad_width), mode='constant')
        elif len(audio) > self.target_length:
            # Trim
            audio = audio[:self.target_length]
        return audio
    
    def _apply_noise_gate(
        self,
        audio: np.ndarray,
        threshold_db: float = -40.0
    ) -> np.ndarray:
        """
        Apply noise gate to remove very quiet segments.
        
        Args:
            audio: Input audio
            threshold_db: Threshold in dB below which to gate
            
        Returns:
            Gated audio
        """
        # Compute frame-wise RMS energy
        frame_length = self.n_fft
        hop_length = self.hop_length
        
        rms = librosa.feature.rms(
            y=audio,
            frame_length=frame_length,
            hop_length=hop_length
        )[0]
        
        # Convert to dB
        rms_db = librosa.amplitude_to_db(rms, ref=np.max)
        
        # Create gate mask
        gate_mask = rms_db > threshold_db
        
        # Upsample mask to audio length
        gate_mask = np.repeat(gate_mask, hop_length)
        gate_mask = gate_mask[:len(audio)]
        
        # Apply gate with smooth transitions
        return audio * gate_mask
    
    def extract_mel_spectrogram(
        self,
        audio: np.ndarray,
        n_mels: Optional[int] = None
    ) -> np.ndarray:
        """
        Extract mel-spectrogram with enhanced parameters.
        
        Args:
            audio: Input audio waveform
            n_mels: Number of mel bands (uses default if None)
            
        Returns:
            Mel-spectrogram in dB scale (n_mels, time_steps)
        """
        n_mels = n_mels or self.n_mels
        
        # Compute mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=n_mels,
            fmin=self.fmin,
            fmax=self.fmax,
            power=2.0
        )
        
        # Convert to dB scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db
    
    def extract_mfcc(
        self,
        audio: np.ndarray,
        include_deltas: bool = True
    ) -> np.ndarray:
        """
        Extract MFCCs with delta and delta-delta features.
        
        Args:
            audio: Input audio waveform
            include_deltas: Whether to include delta features
            
        Returns:
            MFCC features (n_mfcc * (1 or 3), time_steps)
        """
        # Extract MFCCs
        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        if include_deltas:
            # Compute delta features (velocity)
            delta_mfccs = librosa.feature.delta(mfccs)
            
            # Compute delta-delta features (acceleration)
            delta2_mfccs = librosa.feature.delta(mfccs, order=2)
            
            # Stack all features
            mfccs = np.vstack([mfccs, delta_mfccs, delta2_mfccs])
        
        return mfccs
    
    def extract_chromagram(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract chromagram for harmonic content.
        
        Args:
            audio: Input audio waveform
            
        Returns:
            Chromagram (12, time_steps)
        """
        chroma = librosa.feature.chroma_stft(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        return chroma
    
    def extract_spectral_features(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract various spectral features.
        
        Args:
            audio: Input audio waveform
            
        Returns:
            Dictionary of spectral features
        """
        features = {}
        
        # Spectral centroid
        features['spectral_centroid'] = librosa.feature.spectral_centroid(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )[0]
        
        # Spectral rolloff
        features['spectral_rolloff'] = librosa.feature.spectral_rolloff(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )[0]
        
        # Spectral contrast
        features['spectral_contrast'] = librosa.feature.spectral_contrast(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        # Zero crossing rate
        features['zcr'] = librosa.feature.zero_crossing_rate(
            y=audio,
            frame_length=self.n_fft,
            hop_length=self.hop_length
        )[0]
        
        # RMS energy
        features['rms'] = librosa.feature.rms(
            y=audio,
            frame_length=self.n_fft,
            hop_length=self.hop_length
        )[0]
        
        return features
    
    def extract_all_features(
        self,
        audio: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Extract comprehensive feature set.
        
        Args:
            audio: Input audio waveform
            
        Returns:
            Dictionary of all extracted features
        """
        features = {}
        
        # Mel-spectrogram
        features['mel_spec'] = self.extract_mel_spectrogram(audio)
        
        # Multi-scale mel-spectrograms
        if self.use_multi_scale:
            for n_mels in self.mel_scales:
                features[f'mel_spec_{n_mels}'] = self.extract_mel_spectrogram(
                    audio, n_mels=n_mels
                )
        
        # MFCCs with deltas
        features['mfcc'] = self.extract_mfcc(audio, include_deltas=True)
        
        # Chromagram
        features['chroma'] = self.extract_chromagram(audio)
        
        # Spectral features
        spectral = self.extract_spectral_features(audio)
        features.update(spectral)
        
        return features
    
    def normalize_features(
        self,
        features: Dict[str, np.ndarray],
        method: str = 'standard'
    ) -> Dict[str, np.ndarray]:
        """
        Normalize extracted features.
        
        Args:
            features: Dictionary of features
            method: Normalization method ('standard', 'minmax', 'robust')
            
        Returns:
            Normalized features
        """
        normalized = {}
        
        for key, feature in features.items():
            if method == 'standard':
                # Z-score normalization
                mean = np.mean(feature)
                std = np.std(feature) + 1e-8
                normalized[key] = (feature - mean) / std
                
            elif method == 'minmax':
                # Min-max normalization to [0, 1]
                min_val = np.min(feature)
                max_val = np.max(feature)
                normalized[key] = (feature - min_val) / (max_val - min_val + 1e-8)
                
            elif method == 'robust':
                # Robust scaling using percentiles
                q25 = np.percentile(feature, 25)
                q75 = np.percentile(feature, 75)
                iqr = q75 - q25 + 1e-8
                median = np.median(feature)
                normalized[key] = (feature - median) / iqr
                
            else:
                normalized[key] = feature
        
        return normalized
    
    def process_file(
        self,
        audio_path: str,
        normalize: bool = True,
        normalize_method: str = 'standard'
    ) -> Dict[str, np.ndarray]:
        """
        Complete preprocessing pipeline for an audio file.
        
        Args:
            audio_path: Path to audio file
            normalize: Whether to normalize features
            normalize_method: Normalization method
            
        Returns:
            Dictionary of processed features
        """
        # Load audio
        audio = self.load_audio(audio_path)
        
        # Extract features
        features = self.extract_all_features(audio)
        
        # Normalize
        if normalize:
            features = self.normalize_features(features, method=normalize_method)
        
        return features


if __name__ == "__main__":
    # Example usage
    preprocessor = AudioPreprocessor(
        sample_rate=22050,
        duration=4.0,
        n_mels=128,
        use_multi_scale=True
    )
    
    print("Audio Preprocessor initialized successfully!")
    print(f"Target sample rate: {preprocessor.sample_rate} Hz")
    print(f"Duration: {preprocessor.duration} seconds")
    print(f"Multi-scale mel bands: {preprocessor.mel_scales}")
