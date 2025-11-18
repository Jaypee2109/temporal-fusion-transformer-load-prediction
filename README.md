# Diabetes Prediction

This document serves as a comprehensive guide for the **"diabetes-prediction"** project and describes how to correctly set up the development environment and use the code.

---

## 1. Project Setup

This section describes how to set up your project with the correct virtual environment and dependencies defined in `requirements.txt`.

### 1.1 Clone Repository

Clone the project to your local machine and navigate into the directory:

```bash
git clone https://gitlab.hrz.tu-chemnitz.de/wi2/teaching/dsai-leipzig/dsai-grp1.git
cd dsai-grp1
```

### 1.2 Create and Activate Virtual Environment

It is **mandatory** to use a virtual environment (`.venv`) to isolate project dependencies from your global Python installation.

1.  **Create the environment:**

    ```bash
    python -m venv .venv
    ```

2.  **Activate the environment:**

    - **Linux/macOS:**
      ```bash
      source .venv/bin/activate
      ```
    - **Windows (PowerShell):**
      ```bash
      .venv\Scripts\Activate.ps1
      ```
    - **Windows (Cmd/Command Prompt):**
      ```bash
      .venv\Scripts\activate.bat
      ```

    > **Success Check:** If activation was successful, you will see **`(.venv)`** at the beginning of your command line prompt.

### 1.3 Install Dependencies

Since your project uses **`setuptools`** with a **`pyproject.toml`** that references **`requirements.txt`**, install all packages and the project itself in so-called **Editable Mode**.

Ensure you are in the project root directory (where `pyproject.toml` is located):

```bash
pip install -e .
```

This command automatically reads `requirements.txt` and installs all listed packages (e.g., Pandas, Scikit-Learn) into your active environment.

---

## 2. Project Information

### About the Project

This repository contains the code framework and necessary resources for our **Data Science & AI (DSAI)** project on predicting diabetes.

### Project Structure

The project follows a common structure for Python machine learning projects:

```text
.
├── src/                      # Source code
│   └── diabetes_prediction/  # The main Python package
├── data/                     # Data directory
│   ├── raw/                  # Raw source data (e.g., CSV, XPT)
│   └── processed/            # Cleaned data ready for training
├── requirements.txt          # List of dependencies
├── pyproject.toml            # Project configuration
└── README.md                 # This file
```

#### A. Training

To process data and train the model:

TODO

#### B. Prediction (Inference)

To apply the model to new data:

TODO

### Authors

- Julian Pielmaier
- Paul Schauer
- Paul Spannbauer
- Magnus Buchwald

---

### Deactivate Environment

After finishing your work, you can deactivate the virtual environment:

```bash
deactivate
```
