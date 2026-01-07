# Learning Roadmap: Urban Sound Classifier Project

## Complete Topic Breakdown & Learning Timeline

### **Your Current Level:** Good ML Knowledge 
### **Target Level:** Explain this entire DL project confidently

## TOPICS YOU NEED TO LEARN (Organized by Priority)

### **CRITICAL TOPICS (Must Know) - 2-3 Weeks**

#### 1. Deep Learning Fundamentals (Week 1: 7-10 days)
**What you need to know:**
- How neural networks work (forward/backward propagation)
- Loss functions & gradient descent
- Activation functions (ReLU, Sigmoid, Tanh, Softmax)
- Backpropagation algorithm
- Overfitting & regularization (Dropout, L2)

**For this project specifically:**
- **Softmax** - Used in final output layer for 8-class classification
- **Dropout** - Used with p=0.3 to prevent overfitting
- **Batch Normalization** - In CNN layers for stable training

**Learning resources:**
- 3Blue1Brown Neural Networks series (4 hours) - BEST START
- Andrew Ng's DL Course Week 1-2 (free on Coursera)
- Fast.ai Practical Deep Learning (free)

**Time estimate:** 7-10 days (2 hours/day)

#### 2. Convolutional Neural Networks (CNNs) (Days 11-15)
**What you need to know:**
- What convolution operation does
- Filters/kernels & feature maps
- Pooling layers (MaxPool, AvgPool)
- Why CNNs work for images/spectrograms

**For this project specifically:**
- **Conv2D layers** - Extract spatial features from mel-spectrograms
- **MaxPooling** - Downsample feature maps
- **Channel progression** - [64128256512] increasing complexity
- **Receptive fields** - How CNNs see patterns in audio

**In your code:**
```python
# From src/models/cnn_lstm.py
self.cnn1 = ConvBlock(1, 64) # 164 channels
self.cnn2 = ConvBlock(64, 128) # 64128 channels
self.cnn3 = ConvBlock(128, 256) # 128256 channels
self.cnn4 = ConvBlock(256, 512) # 256512 channels
```

**Learning resources:**
- Stanford CS231n CNN lectures (free on YouTube)
- PyTorch CNN tutorial (official docs)

**Time estimate:** 4-5 days (2-3 hours/day)

#### 3. Recurrent Neural Networks & LSTM (Days 16-20)
**What you need to know:**
- Why RNNs for sequential data
- Vanishing gradient problem
- LSTM cells (forget gate, input gate, output gate)
- Bidirectional LSTMs

**For this project specifically:**
- **BiLSTM** - Processes audio sequences forward & backward
- **Hidden states** - 256-dimensional temporal representations
- **2 layers** - Stacked for deeper temporal modeling

**In your code:**
```python
# From src/models/cnn_lstm.py
self.lstm = nn.LSTM(
 input_size=512, # From CNN output
 hidden_size=256, # Hidden state size
 num_layers=2, # Stack 2 LSTM layers
 bidirectional=True, # Forward + backward
 batch_first=True
)
```

**Learning resources:**
- Andrej Karpathy's "The Unreasonable Effectiveness of RNNs"
- Andrew Ng's Sequence Models course
- colah's blog "Understanding LSTM Networks" (MUST READ)

**Time estimate:** 4-5 days (2-3 hours/day)

#### 4. Attention Mechanisms (Days 21-23)
**What you need to know:**
- What attention solves (long sequences problem)
- Query, Key, Value concept
- Multi-head attention
- Why attention provides interpretability

**For this project specifically:**
- **Multi-Head Attention** - 8 heads focusing on different patterns
- **Self-attention** - Audio frames attending to each other
- **Attention weights** - Show which frames were important

**In your code:**
```python
# From src/models/cnn_lstm.py
self.attention = nn.MultiheadAttention(
 embed_dim=512, # Dimension of features
 num_heads=8, # 8 parallel attention mechanisms
 dropout=0.3
)
```

**Learning resources:**
- "Attention is All You Need" paper explained (YouTube)
- Jay Alammar's "Illustrated Transformer" (BEST VISUAL)

**Time estimate:** 2-3 days (2 hours/day)

### **IMPORTANT TOPICS (Should Know) - 1-1.5 Weeks**

#### 5. Audio Processing & Spectrograms (Days 24-26)
**What you need to know:**
- What spectrograms are (time-frequency representation)
- Mel-spectrograms (perceptually-weighted)
- MFCCs (Mel-Frequency Cepstral Coefficients)
- Why audio becomes "images" for CNNs

**For this project specifically:**
- **Mel-Spectrogram** - Main input to model (128 mel bands)
- **Multi-scale** - 3 resolutions (64, 128, 256) capture different details
- **MFCCs** - 40 coefficients for timbral features
- **Chromagram** - 12 pitch classes for harmonic content

**In your code:**
```python
# From src/data/preprocessing.py
mel_spec = librosa.feature.melspectrogram(
 y=audio,
 sr=self.sample_rate,
 n_fft=2048, # FFT window size
 hop_length=512, # Frame shift
 n_mels=128 # Number of mel bands
)
```

**Learning resources:**
- Valerio Velardo's "Audio Signal Processing for ML" (YouTube series)
- librosa documentation & tutorials

**Time estimate:** 2-3 days (2 hours/day)

#### 6. Data Augmentation Techniques (Days 27-28)
**What you need to know:**
- Why augmentation (prevent overfitting, more data)
- Audio augmentation vs image augmentation
- SpecAugment technique

**For this project specifically:**
- **Time Stretching** - Change speed (0.8-1.2x)
- **Pitch Shifting** - ±2 semitones
- **Noise Injection** - Add background noise
- **SpecAugment** - Mask frequency/time bands

**In your code:**
```python
# From src/data/augmentation.py
# Time stretching
stretched = librosa.effects.time_stretch(audio, rate=stretch_rate)

# SpecAugment
spec = self._frequency_mask(spec, num_masks=2, mask_width=10)
spec = self._time_mask(spec, num_masks=2, mask_width=10)
```

**Learning resources:**
- SpecAugment paper (Google Research)
- Data Augmentation for Audio (YouTube)

**Time estimate:** 1-2 days (1-2 hours/day)

#### 7. Advanced Loss Functions (Days 29-30)
**What you need to know:**
- Cross-entropy loss (standard classification)
- Why standard CE fails for imbalanced data
- Focal Loss concept
- Label Smoothing

**For this project specifically:**
- **Focal Loss** - Down-weights easy examples, focuses on hard ones
- **Gamma parameter** - γ=2.0 controls focusing strength
- **Label Smoothing** - ε=0.1 prevents overconfidence

**In your code:**
```python
# From src/training/losses.py
class FocalLoss(nn.Module):
 def __init__(self, gamma=2.0):
 # gamma controls how much to down-weight easy examples
 self.gamma = gamma
 
 def forward(self, logits, targets):
 # (1 - p)^gamma * CE_loss
 # High confidence (p near 1) (1-p) near 0 loss near 0
```

**Learning resources:**
- Focal Loss paper (FAIR)
- Loss Functions Explained (YouTube)

**Time estimate:** 1-2 days (1 hour/day)

### **ADVANCED TOPICS (Nice to Know) - 1 Week**

#### 8. Vision Transformer (ViT) (Days 31-33)
**What you need to know:**
- Transformers for vision (not just NLP)
- Patch embeddings
- Positional encodings

**For this project:**
- **Patch-based processing** - 16×16 patches from spectrogram
- **12-layer transformer** - Deep self-attention
- **Position embeddings** - Learn spatial relationships

**Time estimate:** 2-3 days (optional - you can say "also implemented ViT as alternative")

#### 9. Production Engineering & MLOps (Days 34-37)
**What you need to know:**
- REST APIs (FastAPI basics)
- Docker containers (basic concepts)
- Model serving vs training

**For this project:**
- **FastAPI** - `/predict` endpoint for inference
- **Docker** - Containerization for deployment
- **Async handling** - Non-blocking requests

**Time estimate:** 3-4 days (optional - focus on ML first)

## ⏱ **REALISTIC TIMELINE**

### **Fast Track (Minimum to explain project): 3-4 weeks**
```
Week 1: DL Fundamentals + CNNs
Week 2: RNNs/LSTM + Attention
Week 3: Audio Processing + Loss Functions
Week 4: Practice explaining + Review code
```

### **Thorough Learning (Comfortable with everything): 6-8 weeks**
```
Weeks 1-3: Core DL (CNNs, RNNs, Attention)
Weeks 4-5: Audio ML + Advanced techniques
Weeks 6-7: ViT + Production engineering
Week 8: Practice & build variations
```

### **Daily Time Commitment:**
- **Minimum:** 1-2 hours/day 4 weeks
- **Recommended:** 2-3 hours/day 3 weeks
- **Intensive:** 4-5 hours/day 2 weeks

## **WHAT TO FOCUS ON FOR INTERVIEWS**

### **Priority 1: Core Architecture (Week 1-2)**
You MUST understand:
1. **Why CNN?** Extract spatial patterns from spectrograms
2. **Why LSTM?** Model temporal sequences in audio
3. **Why Attention?** Interpretability + long-range dependencies
4. **How they connect?** CNN features LSTM sequences Attention weights Classification

### **Priority 2: Audio Basics (Week 3)**
You should know:
1. What mel-spectrograms are
2. Why audio spectrogram CNN pipeline works
3. What MFCCs represent

### **Priority 3: Training Details (Week 3)**
Nice to have:
1. Why Focal Loss for imbalanced data
2. What dropout does
3. How augmentation helps

## **RECOMMENDED LEARNING PATH (Step-by-Step)**

### **Week 1: Neural Networks CNNs**
**Day 1-2:** Watch 3Blue1Brown NN series (4 hours total)
**Day 3-4:** Andrew Ng DL Course Week 1 (videos only)
**Day 5-7:** Stanford CS231n CNN lectures + code CNNs in PyTorch

**Goal:** Understand how CNNs extract features from images/spectrograms

### **Week 2: RNNs Attention**
**Day 8-10:** Read colah's LSTM blog, watch Andrej Karpathy RNN lecture
**Day 11-12:** Andrew Ng Sequence Models week
**Day 13-14:** Read "Illustrated Transformer", understand attention

**Goal:** Understand temporal modeling + attention mechanisms

### **Week 3: Audio + Training**
**Day 15-17:** Valerio Velardo audio processing series
**Day 18-19:** Implement mel-spectrogram extraction yourself
**Day 20-21:** Read about Focal Loss, SpecAugment

**Goal:** Understand audio spectrogram features pipeline

### **Week 4: Practice Explaining**
**Day 22-24:** Go through YOUR code line-by-line
**Day 25-26:** Practice explaining architecture on whiteboard
**Day 27-28:** Prepare answers to common questions (see below)

## **INTERVIEW QUESTIONS YOU'LL GET**

### **Question 1: "Explain your architecture"**
**Your answer (30 seconds):**
> "I built a hybrid CNN-LSTM-Attention model for urban sound classification. The CNN layers extract spatial features from mel-spectrograms - think of it like detecting edges and patterns in an image, but for audio. These features are fed into a Bidirectional LSTM to model temporal sequences - how sounds evolve over time. Finally, multi-head attention lets the model focus on the most relevant time frames for classification, which also provides interpretability."

**Study:** Week 1-2 topics

### **Question 2: "Why not just use a regular CNN?"**
**Your answer:**
> "CNNs are great for spatial patterns but don't explicitly model temporal dependencies. Audio has strong temporal structure - a car honk sounds different from a dog bark partly because of how the sound evolves. The LSTM captures these sequential patterns. Also, attention helps with long audio clips where relevant events might be far apart in time."

**Study:** Week 2 - RNN/LSTM motivation

### **Question 3: "What are mel-spectrograms and why use them?"**
**Your answer:**
> "Mel-spectrograms are time-frequency representations of audio that mimic human hearing - the 'mel scale' spaces frequencies perceptually rather than linearly. We use them because they convert 1D audio into 2D images that CNNs can process, while preserving the acoustic information relevant for classification. I also extract MFCCs for timbral features and chromagrams for harmonic content."

**Study:** Week 3 - Audio processing

### **Question 4: "How did you handle class imbalance?"**
**Your answer:**
> "I used Focal Loss instead of standard cross-entropy. Focal Loss down-weights easy examples and focuses training on hard cases. The formula is (1-p)^γ * CE where γ=2.0. When the model is confident (p close to 1), the loss becomes very small, so training focuses on misclassified examples. I also used data augmentation to synthetically balance the dataset."

**Study:** Week 3 - Loss functions

### **Question 5: "What's the attention doing?"**
**Your answer:**
> "The multi-head attention with 8 heads computes relationships between all time frames in the audio. Each head can learn to focus on different patterns - one might attend to onset transients, another to sustained tones. This gives us interpretability: we can visualize which frames contributed most to a prediction. It also helps with long-range dependencies that LSTMs can struggle with."

**Study:** Week 2 - Attention mechanisms

## **QUICK WIN: Explain Without Deep Understanding**

If you need to present **NEXT WEEK** and don't have time to learn everything:

### **Learn these 3 concepts (Weekend crash course):**

1. **CNNs extract features** (like edge detectors for images, but for spectrograms)
 - Watch: 3Blue1Brown CNN video (20 min)
 
2. **LSTMs model sequences** (remember previous information, handle time)
 - Read: colah's LSTM blog (30 min)
 
3. **Attention focuses on important parts** (weighted sum of all timesteps)
 - Read: Jay Alammar's Illustrated Transformer (30 min)

### **Then say:**
> "I implemented a hybrid architecture combining CNNs for feature extraction, LSTMs for temporal modeling, and attention for interpretability. The CNN layers process mel-spectrogram representations of audio, similar to how they process images. The BiLSTM captures how sounds evolve over time. Multi-head attention lets the model focus on the most relevant moments in the audio clip."

**This gives you 70% of what you need with 10% of the learning time!**

## **CONFIDENCE CHECKLIST**

**After Week 1, you should be able to:**
- [ ] Explain what CNNs do
- [ ] Describe your Conv2D layers
- [ ] Explain forward propagation
- [ ] Describe dropout & batch norm

**After Week 2, you should be able to:**
- [ ] Explain why LSTMs for audio
- [ ] Describe bidirectional processing
- [ ] Explain attention mechanism
- [ ] Draw the architecture on whiteboard

**After Week 3, you should be able to:**
- [ ] Explain mel-spectrograms
- [ ] Describe your feature extraction
- [ ] Explain Focal Loss
- [ ] Discuss data augmentation

**After Week 4, you should be able to:**
- [ ] Walk through code confidently
- [ ] Answer "why" questions
- [ ] Discuss tradeoffs & alternatives
- [ ] Explain performance metrics

## **BEST LEARNING RESOURCES (Ranked)**

### ** Top 3 (Absolutely watch/read these):**
1. **3Blue1Brown Neural Networks series** (YouTube) - 4 hours, visual intuition
2. **colah's "Understanding LSTM Networks"** (Blog) - 30 min, best LSTM explanation
3. **Jay Alammar's "Illustrated Transformer"** (Blog) - 30 min, attention visuals

### ** Also very good:**
4. **Fast.ai Practical Deep Learning** (Course) - Free, code-first approach
5. **Stanford CS231n** (YouTube) - CNNs in depth
6. **Valerio Velardo Audio ML** (YouTube) - Audio-specific

### ** If you have more time:**
7. **Andrew Ng Deep Learning Specialization** (Coursera) - Comprehensive
8. **Papers (optional):** Focal Loss, SpecAugment, Vision Transformer

## **LEARNING TIPS**

1. **Code along** - Don't just watch, implement tiny versions
2. **Visualize everything** - Draw architectures, plot spectrograms
3. **Teach someone** - Explain to a friend (or rubber duck)
4. **Focus on intuition first** - Math details can come later
5. **Use your own code** - Walk through your project as learning material

## **TL;DR - Absolute Minimum to Know**

**3 Concepts (1 hour learning):**
1. **CNN** = Pattern detector for spectrograms (like images)
2. **LSTM** = Sequence processor for time evolution
3. **Attention** = Weighted focus on important timesteps

**1 Sentence explanation:**
> "Hybrid CNN-LSTM-Attention: CNN extracts features from audio spectrograms, BiLSTM models temporal sequences, multi-head attention focuses on relevant frames."

**Timeline:**
- Crash course: 1 weekend
- Confident: 3-4 weeks
- Expert: 6-8 weeks

## **FINAL ANSWER TO YOUR QUESTION**

**How fast can you learn this?**

- **To explain the project:** 3-4 weeks (2-3 hours/day)
- **To be comfortable:** 6-8 weeks (2 hours/day)
- **To fake it for interview:** 1 weekend (crash course above)

**You already know ML, so:**
- You understand train/test splits, overfitting, metrics
- You know gradient descent, backprop concepts
- You're familiar with Python & NumPy

**You just need to learn:**
- CNNs (1 week)
- RNNs/LSTM (1 week)
- Attention (3-4 days)
- Audio processing (2-3 days)

**Start with the Fast Track (3-4 weeks) and you'll be ready to ace interviews!**

**Good luck! You've got this! **
