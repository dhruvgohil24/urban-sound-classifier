"""
PyTorch Dataset for Urban Sound Classification

Implements efficient data loading with preprocessing, caching, and augmentation.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from pathlib import Path
from typing import Dict, Optional, Tuple, List, Callable
import json
import pickle
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from data.preprocessing import AudioPreprocessor
from data.augmentation import AugmentationPipeline


class UrbanSoundDataset(Dataset):
    """
    Dataset for urban sound classification with preprocessing and augmentation.
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        preprocessor: Optional[AudioPreprocessor] = None,
        augmenter: Optional[AugmentationPipeline] = None,
        use_cache: bool = True,
        cache_dir: Optional[str] = None,
        transform: Optional[Callable] = None,
        class_names: Optional[List[str]] = None
    ):
        """
        Initialize dataset.
        
        Args:
            data_dir: Directory containing audio files
            split: Dataset split ('train', 'val', 'test')
            preprocessor: Audio preprocessor instance
            augmenter: Audio augmenter instance
            use_cache: Whether to cache preprocessed features
            cache_dir: Directory for cache files
            transform: Additional transforms
            class_names: List of class names
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.use_cache = use_cache
        self.transform = transform
        
        # Initialize preprocessor
        if preprocessor is None:
            self.preprocessor = AudioPreprocessor()
        else:
            self.preprocessor = preprocessor
        
        # Augmentation only for training
        self.augmenter = augmenter if split == 'train' else None
        
        # Set up cache
        if cache_dir is None:
            cache_dir = self.data_dir / 'cache'
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Load class names
        if class_names is None:
            self.class_names = self._load_class_names()
        else:
            self.class_names = class_names
        
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.num_classes = len(self.class_names)
        
        # Load file list
        self.samples = self._load_samples()
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
        print(f"Classes: {self.class_names}")
    
    def _load_class_names(self) -> List[str]:
        """Load class names from directory structure or metadata."""
        # Try to load from JSON file
        metadata_path = self.data_dir / 'metadata.json'
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                return metadata.get('classes', [])
        
        # Otherwise, infer from directory structure
        class_dirs = sorted([d.name for d in self.data_dir.iterdir() if d.is_dir()])
        return class_dirs
    
    def _load_samples(self) -> List[Dict]:
        """Load list of audio file paths and labels."""
        samples = []
        
        # Assume directory structure: data_dir / class_name / audio_files
        for class_name in self.class_names:
            class_dir = self.data_dir / class_name
            if not class_dir.exists():
                continue
            
            # Find all audio files
            audio_extensions = ['.wav', '.mp3', '.flac', '.ogg']
            for ext in audio_extensions:
                audio_files = list(class_dir.glob(f'*{ext}'))
                
                for audio_path in audio_files:
                    samples.append({
                        'path': str(audio_path),
                        'class': class_name,
                        'label': self.class_to_idx[class_name]
                    })
        
        return samples
    
    def _get_cache_path(self, audio_path: str) -> Path:
        """Get cache file path for preprocessed features."""
        # Create unique cache filename based on audio path and settings
        cache_name = f"{Path(audio_path).stem}_{self.split}.pkl"
        return self.cache_dir / cache_name
    
    def _load_from_cache(self, cache_path: Path) -> Optional[Dict]:
        """Load preprocessed features from cache."""
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"Error loading cache {cache_path}: {e}")
                return None
        return None
    
    def _save_to_cache(self, cache_path: Path, features: Dict):
        """Save preprocessed features to cache."""
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(features, f)
        except Exception as e:
            print(f"Error saving cache {cache_path}: {e}")
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (features, label)
        """
        sample = self.samples[idx]
        audio_path = sample['path']
        label = sample['label']
        
        # Try to load from cache
        cache_path = self._get_cache_path(audio_path)
        features = None
        
        if self.use_cache:
            features = self._load_from_cache(cache_path)
        
        # If not in cache, preprocess
        if features is None:
            # Load audio
            audio = self.preprocessor.load_audio(audio_path)
            
            # Apply augmentation (training only)
            if self.augmenter is not None:
                audio = self.augmenter.augment_audio(audio)
            
            # Extract features
            features = self.preprocessor.extract_all_features(audio)
            
            # Normalize
            features = self.preprocessor.normalize_features(features)
            
            # Cache if enabled
            if self.use_cache and self.split != 'train':  # Don't cache augmented training data
                self._save_to_cache(cache_path, features)
        
        # Convert to tensor
        # Use mel-spectrogram as primary feature
        mel_spec = torch.FloatTensor(features['mel_spec']).unsqueeze(0)  # Add channel dim
        
        # Apply spectrogram augmentation (training only)
        if self.augmenter is not None:
            mel_spec_np = mel_spec.squeeze(0).numpy()
            mel_spec_np = self.augmenter.augment_spectrogram(mel_spec_np)
            mel_spec = torch.FloatTensor(mel_spec_np).unsqueeze(0)
        
        # Apply additional transforms
        if self.transform is not None:
            mel_spec = self.transform(mel_spec)
        
        return mel_spec, label
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Compute class weights for imbalanced datasets.
        
        Returns:
            Tensor of class weights
        """
        # Count samples per class
        class_counts = torch.zeros(self.num_classes)
        for sample in self.samples:
            class_counts[sample['label']] += 1
        
        # Compute weights (inverse frequency)
        total_samples = len(self.samples)
        class_weights = total_samples / (self.num_classes * class_counts)
        
        return class_weights


def create_dataloaders(
    train_dir: str,
    val_dir: str,
    test_dir: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 4,
    preprocessor: Optional[AudioPreprocessor] = None,
    augmenter: Optional[AugmentationPipeline] = None,
    **kwargs
) -> Dict[str, DataLoader]:
    """
    Create train, val, and test dataloaders.
    
    Args:
        train_dir: Training data directory
        val_dir: Validation data directory
        test_dir: Test data directory (optional)
        batch_size: Batch size
        num_workers: Number of worker processes
        preprocessor: Audio preprocessor
        augmenter: Audio augmenter (for training)
        **kwargs: Additional arguments for Dataset
        
    Returns:
        Dictionary of dataloaders
    """
    # Create datasets
    train_dataset = UrbanSoundDataset(
        train_dir,
        split='train',
        preprocessor=preprocessor,
        augmenter=augmenter,
        **kwargs
    )
    
    val_dataset = UrbanSoundDataset(
        val_dir,
        split='val',
        preprocessor=preprocessor,
        augmenter=None,
        **kwargs
    )
    
    # Create dataloaders
    dataloaders = {
        'train': DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True
        ),
        'val': DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    }
    
    # Add test dataloader if provided
    if test_dir is not None:
        test_dataset = UrbanSoundDataset(
            test_dir,
            split='test',
            preprocessor=preprocessor,
            augmenter=None,
            **kwargs
        )
        dataloaders['test'] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    return dataloaders


if __name__ == "__main__":
    # Example usage
    from preprocessing import AudioPreprocessor
    from augmentation import AugmentationPipeline
    
    # Create preprocessor and augmenter
    preprocessor = AudioPreprocessor(
        sample_rate=22050,
        duration=4.0,
        n_mels=128
    )
    
    augmenter = AugmentationPipeline(
        sample_rate=22050,
        time_stretch_prob=0.3,
        pitch_shift_prob=0.3,
        noise_prob=0.4,
        spec_augment_prob=0.5
    )
    
    print("Dataset module loaded successfully!")
