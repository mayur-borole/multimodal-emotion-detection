# GitHub Setup Script for Multimodal Emotion Detection
# Run this script after restarting PowerShell

Write-Host "Setting up Git repository..." -ForegroundColor Green

# Navigate to project directory
cd C:\Users\mayur\Downloads\backup

# Initialize git repository
git init

# Configure git (REPLACE WITH YOUR DETAILS)
git config user.name "Your Name"
git config user.email "your.email@example.com"

# Add all files
git add .

# Commit changes
git commit -m "Initial commit: Multimodal Emotion Detection System"

Write-Host "`nGit repository initialized successfully!" -ForegroundColor Green
Write-Host "`nNext steps:" -ForegroundColor Yellow
Write-Host "1. Go to https://github.com and create a new repository named 'multimodal-emotion-detection'" -ForegroundColor Cyan
Write-Host "2. Copy the repository URL" -ForegroundColor Cyan
Write-Host "3. Run these commands (replace YOUR_USERNAME):" -ForegroundColor Cyan
Write-Host "   git remote add origin https://github.com/YOUR_USERNAME/multimodal-emotion-detection.git" -ForegroundColor White
Write-Host "   git branch -M main" -ForegroundColor White
Write-Host "   git push -u origin main" -ForegroundColor White
