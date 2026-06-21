# Cross Platform Toxicity Detection System

An AI-powered toxicity detection platform that analyzes and identifies toxic user behavior across multiple social media platforms. The system combines Natural Language Processing (NLP), Machine Learning, and interactive visualizations to detect, analyze, and explain toxic content from Twitter/X and Discord datasets.

## Features

* Cross-platform toxicity analysis
* Twitter/X toxicity detection
* Discord toxicity detection
* User toxicity profiling
* CSV dataset analysis
* Explainable AI (XAI) predictions
* Interactive Streamlit dashboard
* Toxicity leaderboard generation
* Synthetic dataset generation
* Real-time toxicity analysis workflows

## Tech Stack

### Programming Language

* Python

### Machine Learning & NLP

* Transformers
* Hugging Face
* Scikit-learn
* Pandas
* NumPy

### Dashboard

* Streamlit

### Data Processing

* JSON
* CSV
* Custom preprocessing pipelines

## Project Structure

```text
Cross-Platform-Toxicity-Detection/
│
├── core/                # Core analysis modules
├── data/                # Generated reports and data
├── dataset/             # Training datasets
├── ml/                  # Model training and inference
├── scripts/             # Utility and preprocessing scripts
├── streamlit_app/       # Streamlit dashboard
├── Screenshots/         # Project screenshots
├── README.md
└── .gitignore
```

## Main Modules

### Core Analysis

* Cross-platform user analysis
* CSV toxicity analysis
* Twitter live analysis
* Explainable AI analysis

### Machine Learning

* Model training
* Model inference
* Toxicity prediction
* Dataset preprocessing

### Streamlit Dashboard

* Dashboard overview
* User toxicity analysis
* CSV file analysis
* Twitter toxicity analysis
* Interactive reports

## Installation

### Clone Repository

```bash
git clone https://github.com/deepu-164/cross-platform-toxicity-detection.git
cd cross-platform-toxicity-detection
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

```bash
streamlit run streamlit_app/app.py
```

The application will be available at:

```text
http://localhost:8501
```

## Model Files

The trained model files are not included in this repository because they exceed GitHub file size limits.

To run inference, place the trained model inside:

```text
ml/trained_model/
```

The repository includes all code required for training, preprocessing, and inference.

## Screenshots

### Dashboard

![Dashboard](Screenshots/Dashboard.png)

### Cross Platform User Analysis

![Cross Platform User Analysis](Screenshots/Cross_Platform_User_Analysis.png)

### CSV Toxicity Analysis

![CSV Toxicity Analysis](Screenshots/CSV_Toxicity_Analysis.png)

### Twitter Live Toxicity Analysis

![Twitter Live Toxicity Analysis](Screenshots/Twitter_Live_Toxicity_Analysis.png)

## Future Enhancements

* Real-time social media monitoring
* Multi-language toxicity detection
* Advanced user behavior profiling
* Cloud deployment
* API integration for external platforms

## Author

Deepu G

GitHub: https://github.com/deepu-164
