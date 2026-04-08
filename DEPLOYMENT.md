# Deployment Guide

## Overview

This guide provides step-by-step instructions for deploying the Warehouse Order Fulfillment Environment to various platforms.

## Table of Contents

1. [Local Development Setup](#local-development-setup)
2. [Docker Deployment](#docker-deployment)
3. [HuggingFace Spaces Deployment](#huggingface-spaces-deployment)
4. [GitHub Repository Setup](#github-repository-setup)
5. [Production Considerations](#production-considerations)

---

## Local Development Setup

### Prerequisites

- Python 3.8+
- Git
- pip

### Setup Instructions

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/warehouse_env.git
cd warehouse_env

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies (optional)
pip install -r requirements-dev.txt

# Run baseline evaluation
python scripts/baseline_inference.py

# Run example integration
python scripts/example_integration.py

# Run tests (if pytest installed)
python -m pytest tests/ -v
```

---

## Docker Deployment

### Building Docker Image

```bash
# Build image with tag
docker build -t warehouse-env:latest .

# Build with specific version tag
docker build -t warehouse-env:1.0.0 .

# Build for multiple platforms (requires buildx)
docker buildx build --platform linux/amd64,linux/arm64 -t warehouse-env:latest .
```

### Running Locally

```bash
# Run baseline evaluation
docker run --rm warehouse-env:latest python scripts/baseline_inference.py

# Run with output volume
docker run --rm -v $(pwd)/outputs:/app/outputs warehouse-env:latest \
    python scripts/baseline_inference.py

# Run interactive shell
docker run --rm -it warehouse-env:latest /bin/bash

# Run Gradio web interface
docker run -p 7860:7860 warehouse-env:latest python app.py
# Access at http://localhost:7860
```

### Docker Compose (Optional)

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  warehouse-env:
    build: .
    ports:
      - "7860:7860"
    volumes:
      - ./outputs:/app/outputs
      - ./logs:/app/logs
    environment:
      - PYTHONUNBUFFERED=1
    command: python app.py
```

Run with:

```bash
docker-compose up --build
```

---

## HuggingFace Spaces Deployment

### Prerequisites

- HuggingFace account (https://huggingface.co)
- Git LFS (for large files)
- GitHub account (for GitHub-connected spaces)

### Step 1: Create a New Space

1. Go to https://huggingface.co/spaces/new
2. Fill in the form:
   - **Owner**: Select your user or organization
   - **Space Name**: `warehouse-env`
   - **License**: MIT
   - **SDK**: Docker
   - **Space Hardware**: CPU (basic) or GPU (for faster inference)
3. Click "Create Space"

### Step 2: Push Code to HuggingFace

```bash
# Clone the space repository
git clone https://huggingface.co/spaces/YOUR_USERNAME/warehouse-env
cd warehouse-env

# Copy all project files into this directory
# (Exclude .git and __pycache__)
cp -r ../warehouse_env/* .

# Commit and push
git add -A
git commit -m "Initial warehouse environment deployment"
git push
```

### Step 3: Configure App Settings

The Space automatically detects:
- `Dockerfile` → Docker-based space
- `app.py` → Gradio/Streamlit entry point
- `requirements.txt` → Python dependencies

Your space will start building automatically!

### Step 4: Access Your Space

Once built, access at:
```
https://huggingface.co/spaces/YOUR_USERNAME/warehouse-env
```

### Monitoring Building

1. Check the build logs in the Space UI
2. The first build may take 5-10 minutes
3. Subsequent builds are faster (Docker layer caching)

### Custom Domain (Optional)

1. In Space Settings → Domain
2. Configure custom domain (requires DNS setup)

---

## GitHub Repository Setup

### Creating Repository

```bash
# Initialize git (if not already done)
git init

# Add all files
git add -A

# Initial commit
git commit -m "Initial commit: Warehouse Order Fulfillment Environment"

# Add remote
git remote add origin https://github.com/YOUR_USERNAME/warehouse_env.git

# Push to GitHub
git branch -M main
git push -u origin main
```

### GitHub Actions CI/CD (Optional)

Create `.github/workflows/test.yml`:

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ['3.8', '3.9', '3.10', '3.11']

    steps:
    - uses: actions/checkout@v2
    
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: ${{ matrix.python-version }}
    
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
        pip install pytest pytest-cov
    
    - name: Run tests
      run: pytest tests/ -v
    
    - name: Run baseline evaluation
      run: python scripts/baseline_inference.py
```

### GitHub Actions Docker Build

Create `.github/workflows/docker.yml`:

```yaml
name: Docker Build

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    
    - name: Build Docker image
      run: docker build -t warehouse-env:latest .
    
    - name: Run tests in Docker
      run: docker run --rm warehouse-env:latest python scripts/baseline_inference.py
```

---

## Production Considerations

### 1. Security

- [ ] Review all dependencies for CVEs
- [ ] Use Python 3.11+ for security patches
- [ ] Implement rate limiting for API endpoints
- [ ] Use secrets management for credentials

```bash
# Check for dependency vulnerabilities
pip install safety
safety check
```

### 2. Monitoring

- [ ] Set up logging
- [ ] Monitor resource usage
- [ ] Track evaluation metrics
- [ ] Set up alerting

### 3. Scalability

- [ ] Consider using GPU for faster inference
- [ ] Implement caching for repeated evaluations
- [ ] Use async patterns for web interface
- [ ] Consider distributed evaluation

### 4. Documentation

- [ ] Keep README updated
- [ ] Document all API changes
- [ ] Maintain changelog
- [ ] Include example notebooks

### 5. Testing

```bash
# Full test suite
pytest tests/ -v --cov=openenv --cov-report=html

# Performance testing
python scripts/benchmark.py

# Load testing (if web interface)
locust -f locustfile.py
```

### 6. Versioning

```bash
# Tag releases
git tag -a v1.0.0 -m "Release version 1.0.0"
git push origin v1.0.0

# Update version in:
# - setup.py
# - openenv/__init__.py
# - README.md
```

---

## Troubleshooting

### Docker Build Fails

```bash
# Clear Docker cache and rebuild
docker system prune -a
docker build --no-cache -t warehouse-env:latest .
```

### Dependencies Issues

```bash
# Recreate virtual environment
rm -rf venv
python -m venv venv
pip install -r requirements.txt
```

### HuggingFace Space Not Building

1. Check build logs in Space UI
2. Verify `Dockerfile` syntax
3. Ensure all required files are committed
4. Check that `app.py` doesn't have syntax errors

### Memory Issues in Container

```dockerfile
# In Dockerfile, adjust resource limits
# Use smaller models or datasets
# Consider using streaming for large data
```

---

## Next Steps

1. **Test locally** with `python scripts/baseline_inference.py`
2. **Build Docker image** and test with `docker build`
3. **Deploy to HuggingFace** following the steps above
4. **Monitor performance** and gather feedback
5. **Iterate** on improvements

---

## Support Resources

- **HuggingFace Spaces Docs**: https://huggingface.co/docs/hub/spaces
- **Docker Documentation**: https://docs.docker.com/
- **GitHub Actions**: https://docs.github.com/en/actions

---

**Last Updated**: April 2024
