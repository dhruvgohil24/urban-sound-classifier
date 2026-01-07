# GitHub Repository Setup Instructions

Follow these steps to push this project to GitHub.

## Step 1: Create Repository on GitHub

1. Go to https://github.com/new
2. Repository name: `urban-sound-classifier`
3. Description: `Deep Learning-based Urban Sound Pollution Classifier using PyTorch with CNN-LSTM-Attention and Vision Transformer models`
4. Select: **Public** (or Private if you prefer)
5. **DO NOT** initialize with README, .gitignore, or LICENSE (we already have these)
6. Click "Create repository"

## Step 2: Push Your Code

Run these commands in your terminal (from the project directory):

```bash
# Navigate to project directory
cd /Users/dhruvgohil/Desktop/Coding/urban_sound_classifier

# Stage all files
git add .

# Create initial commit
git commit -m "Initial commit: Urban Sound Pollution Classifier with PyTorch CNN-LSTM-Attention and ViT models"

# Add remote repository
git remote add origin https://github.com/dhruvgohil24/urban-sound-classifier.git

# Push to GitHub
git push -u origin main
```

## Step 3: Verify Upload

1. Visit https://github.com/dhruvgohil24/urban-sound-classifier
2. Check that all files are present
3. Verify README.md displays correctly

## Step 4: Test Clone and Setup

To verify others can use it:

```bash
# In a different directory
cd /tmp
git clone https://github.com/dhruvgohil24/urban-sound-classifier.git
cd urban-sound-classifier
./setup.sh
source venv/bin/activate
python final_demo.py
```

## What Gets Pushed

The following files/folders will be committed:
- Source code (src/)
- Configuration (configs/)
- Documentation (README.md, REPORT.md, etc.)
- Demo scripts (demo.py, final_demo.py)
- Docker setup (Dockerfile, docker-compose.yml)
- Setup scripts (setup.sh, requirements.txt)
- Notebooks (notebooks/)
- Empty directories with .gitkeep files (data/, models/, logs/)

## What Gets Excluded (.gitignore)

These will NOT be pushed:
- Python cache (__pycache__, *.pyc)
- Virtual environments (venv/, ml-env/)
- Raw data files (data/raw/*)
- Trained model checkpoints (models/*.pth)
- Generated outputs (outputs/*.png, logs/*.log)
- IDE configs (.vscode/, .idea/)

## Troubleshooting

### If repository already exists
```bash
git remote remove origin
git remote add origin https://github.com/dhruvgohil24/urban-sound-classifier.git
git push -u origin main
```

### If main branch doesn't exist
```bash
git branch -M main
git push -u origin main
```

### Authentication Issues
If prompted for username/password, use a Personal Access Token:
1. Go to GitHub Settings > Developer settings > Personal access tokens
2. Generate new token with 'repo' scope
3. Use token as password when prompted

## Repository URL

After setup, share this URL:
```
https://github.com/dhruvgohil24/urban-sound-classifier
```

Anyone can then clone and run:
```bash
git clone https://github.com/dhruvgohil24/urban-sound-classifier.git
cd urban-sound-classifier
./setup.sh
source venv/bin/activate
python final_demo.py
```
