
# Diabetes Progression Regressor (Ridge Regression)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-red)
![Docker](https://img.shields.io/badge/Docker-Containerized-blue)
![Project](https://img.shields.io/badge/AI%20Challenge-02%2F20-green)

## Project Overview

An interactive machine learning application that predicts a quantitative measure of diabetes disease progression one year after baseline using Ridge Regression.

The application provides an interactive Streamlit interface for exploring model predictions, regression coefficients, cross-validation performance, and the impact of L2 regularization.

This project is the second milestone in my 20 AI Projects Challenge, consisting of 10 Machine Learning and 10 Deep Learning projects.

## Project Objectives

- Understand supervised regression problems.
- Explore Ridge Regression and L2 regularization.
- Investigate the impact of the alpha hyperparameter.
- Analyze positive and negative regression coefficients.
- Evaluate regression performance using multiple metrics.
- Build and run a containerized machine learning application.
- Conduct reproducible experiments using Docker.

## Dataset

The project uses the built-in Diabetes Dataset provided by Scikit-learn.

| Property | Description |
|---|---|
| Total samples | 442 |
| Input features | 10 |
| Target variables | 1 |
| Learning type | Supervised Learning |
| Problem type | Regression |
| Target | Quantitative disease progression after one year |
| Data preprocessing | Pre-scaled features |

### Input Features

| Feature | Description |
|---|---|
| age | Age |
| sex | Sex |
| bmi | Body mass index |
| bp | Average blood pressure |
| s1 | Total serum cholesterol |
| s2 | Low-density lipoproteins |
| s3 | High-density lipoproteins |
| s4 | Total cholesterol / HDL ratio |
| s5 | Possibly log of serum triglycerides |
| s6 | Blood sugar level |

The input features are scaled and centered. Therefore, their values do not represent original clinical measurement units.

## Machine Learning Algorithm

### Ridge Regression

Ridge Regression is a regularized linear regression algorithm that introduces an L2 penalty to reduce the magnitude of model coefficients.

The objective function is:

$$
\min_{w,b}
\left[
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
+
\alpha\sum_{j=1}^{p}w_j^2
\right]
$$

Where:

- y represents the actual target.
- y_hat represents the predicted target.
- w represents the regression coefficients.
- b represents the intercept.
- alpha controls the strength of regularization.

### Alpha Hyperparameter

- Alpha = 0: No regularization.
- Small alpha: Weak regularization.
- Large alpha: Strong regularization.
- Excessive regularization may lead to underfitting.

## Application Features

- Interactive alpha adjustment from 0 to 10.
- Ten adjustable input features.
- Real-time disease progression predictions.
- Five-fold cross-validation R² score.
- Interactive regression coefficient visualization.
- Docker-based application deployment.

## Regularization Experiments

Four alpha values were evaluated through the Streamlit application while keeping all input features at zero.

| Alpha | Application CV R² | Predicted Progression |
|---:|---:|---:|
| 0.0 | 0.482 | 152.1 |
| 0.1 | 0.480 | 152.1 |
| 1.0 | 0.410 | 152.1 |
| 10.0 | 0.138 | 152.1 |

### Key Observations

- Alpha = 0 achieved the highest application cross-validation score among the tested values.
- Alpha = 0.1 substantially reduced several coefficient magnitudes while maintaining comparable performance.
- Increasing alpha to 1.0 reduced predictive performance.
- Alpha = 10.0 produced substantial coefficient shrinkage and significantly lower R², suggesting underfitting.
- Predictions remained unchanged when all input features were zero because the prediction depended on the intercept.

## Model Evaluation

A separate evaluation script was implemented to assess model performance without modifying the original application.

### Evaluation Configuration

| Parameter | Value |
|---|---|
| Total samples | 442 |
| Training samples | 353 |
| Testing samples | 89 |
| Test size | 20% |
| Random state | 42 |
| Cross-validation | 5-Fold KFold |
| Shuffle | True |
| Tested alpha values | 0.0, 0.1, 1.0, 10.0 |
| Model selection criterion | Training CV Mean R² |

Cross-validation was performed exclusively on the training set. The held-out test set was used to report predictive performance.

### Evaluation Results

| Alpha | MAE | MSE | RMSE | Test R² | CV Mean R² | CV Std |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 42.7941 | 2900.1936 | 53.8534 | 0.4526 | 0.4804 | 0.0409 |
| 0.1 | 42.9969 | 2856.4869 | 53.4461 | 0.4609 | 0.4786 | 0.0325 |
| 1.0 | 46.1389 | 3077.4159 | 55.4745 | 0.4192 | 0.3937 | 0.0151 |
| 10.0 | 58.0308 | 4443.9526 | 66.6630 | 0.1612 | 0.1134 | 0.0193 |

### Cross-Validation Results

| Alpha | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.4701 | 0.5368 | 0.4111 | 0.4913 | 0.4925 |
| 0.1 | 0.4693 | 0.5179 | 0.4225 | 0.4829 | 0.5004 |
| 1.0 | 0.4019 | 0.3736 | 0.3880 | 0.3871 | 0.4180 |
| 10.0 | 0.0908 | 0.0951 | 0.1424 | 0.1120 | 0.1265 |

### Selected Model

Based on the predefined cross-validation selection criterion, alpha = 0.0 achieved the highest mean R² among the four tested values.

| Metric | Result |
|---|---:|
| Selected Alpha | 0.0 |
| CV Mean R² | 0.4804 |
| CV Standard Deviation | 0.0409 |
| Test R² | 0.4526 |
| MAE | 42.7941 |
| RMSE | 53.8534 |

Alpha = 0.1 achieved the highest observed test R² and lowest test RMSE. However, the final selection was based on training cross-validation rather than test-set performance.

The application and standalone evaluation use different cross-validation configurations. Consequently, their reported scores are not directly equivalent.

Full evaluation output is available in [evaluation_results.txt](evaluation_results.txt).

## Functional Testing

The application was tested by modifying individual input features while maintaining alpha = 0.1.

| Test Case | BMI | HDL (s3) | Prediction | CV R² |
|---|---:|---:|---:|---:|
| Baseline | 0.00 | 0.00 | 152.1 | 0.480 |
| Increased BMI | 0.10 | 0.00 | 201.1 | 0.480 |
| Increased HDL | 0.00 | 0.10 | 133.6 | 0.480 |

### Observations

- Increasing BMI increased the predicted progression value.
- Increasing HDL decreased the predicted progression value.
- Changing inference inputs did not affect cross-validation performance.
- The observed prediction changes were consistent with the signs of the learned regression coefficients.

These experiments demonstrate model behavior and do not establish clinical causality.

## Application Screenshots

### Default Configuration — Alpha = 1.0

![Baseline](screenshots/baseline-alpha-1.png)

### No Regularization — Alpha = 0.0

![No Regularization](screenshots/alpha-0-no-regularization.png)

### Weak Regularization — Alpha = 0.1

![Weak Regularization](screenshots/alpha-0.1-weak-regularization.png)

### Strong Regularization — Alpha = 10.0

![Strong Regularization](screenshots/alpha-10-strong-regularization.png)

### Prediction Test — Increased BMI

![High BMI Prediction](screenshots/prediction-high-bmi.png)

### Prediction Test — Increased HDL

![High HDL Prediction](screenshots/prediction-high-hdl.png)

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Scikit-learn | Machine learning and evaluation |
| Pandas | Data handling |
| NumPy | Numerical computations |
| Streamlit | Interactive web application |
| Matplotlib | Visualization dependency |
| Docker | Containerization |
| Git | Version control |
| GitHub | Source code hosting |

## Project Structure

```text
2-diabetes-regression/
|
|-- app.py
|-- evaluate_model.py
|-- evaluation_results.txt
|-- requirements.txt
|-- Dockerfile
|-- .dockerignore
|-- .gitignore
|-- README.md
|
`-- screenshots/
    |-- baseline-alpha-1.png
    |-- alpha-0-no-regularization.png
    |-- alpha-0.1-weak-regularization.png
    |-- alpha-10-strong-regularization.png
    |-- prediction-high-bmi.png
    `-- prediction-high-hdl.png
```

## Running the Application with Docker

### Prerequisites

- Docker installed and running.
- Git for cloning the repository.

### Build the Docker Image

From the project directory:

```bash
docker build -t diabetes-regressor:1.0 .
```

### Run the Docker Container

```bash
docker run -d -p 8502:8501 --name diabetes-app diabetes-regressor:1.0
```

### Access the Application

Open the following URL in your browser:

```text
http://localhost:8502
```

### Verify the Running Container

```bash
docker ps
```

### Stop the Container

```bash
docker stop diabetes-app
```

### Remove the Container

```bash
docker rm diabetes-app
```

## Running Model Evaluation

The evaluation script can be executed using the existing Docker image without rebuilding it.

### Windows PowerShell

```powershell
docker run --rm -v "${PWD}/evaluate_model.py:/app/evaluate_model.py:ro" diabetes-regressor:1.0 python /app/evaluate_model.py
```

### Save Evaluation Results

```powershell
docker run --rm -v "${PWD}/evaluate_model.py:/app/evaluate_model.py:ro" diabetes-regressor:1.0 python /app/evaluate_model.py | Tee-Object -FilePath evaluation_results.txt
```

The evaluation container is automatically removed after execution, and the evaluation script is mounted in read-only mode.

## Running Locally Without Docker

As an alternative to Docker, install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

Run the evaluation script:

```bash
python evaluate_model.py
```

The Docker workflow was tested successfully. The local installation workflow is provided as an alternative.

## Key Learning Outcomes

- Understanding regression and continuous target prediction.
- Applying Ridge Regression and L2 regularization.
- Exploring hyperparameter sensitivity.
- Understanding coefficient shrinkage.
- Recognizing potential underfitting.
- Evaluating regression models using MAE, MSE, RMSE, and R².
- Understanding training, evaluation, and inference.
- Performing reproducible cross-validation experiments.
- Managing multiple Docker containers simultaneously.
- Using Docker port mapping and read-only bind mounts.
- Documenting machine learning experiments.

## Limitations

- The dataset contains only 442 samples.
- Only four alpha values were evaluated.
- The held-out evaluation uses a single train-test split.
- Linear regression may not capture complex nonlinear relationships.
- The original dataset is pre-scaled.
- Dependency versions are not fully pinned.
- The application has not been clinically validated.

This project is intended for educational and experimental purposes only. It must not be used for medical diagnosis or treatment decisions.

## Future Improvements

- Perform more extensive hyperparameter tuning.
- Compare Ridge with Linear Regression, Lasso, and Elastic Net.
- Explore nonlinear regression algorithms.
- Add residual analysis and prediction error visualizations.
- Evaluate model stability using repeated cross-validation.
- Improve the user interface.
- Add automated tests.
- Pin dependency versions.
- Explore cloud deployment.

## AI Projects Challenge

| Category | Completed | Total |
|---|---:|---:|
| Machine Learning | 2 | 10 |
| Deep Learning | 0 | 10 |
| Overall | 2 | 20 |

## Author

**Hossam Abd Elgwad**

Mathematics and Computer Science Graduate

Interested in Artificial Intelligence, Machine Learning, Deep Learning, Data Analysis, and Software Engineering.

## Acknowledgments

The original application was provided as part of an AI course project.

My contributions include Docker-based deployment, functional testing, regularization experiments, standalone model evaluation, performance analysis, reproducibility verification, and technical documentation.
