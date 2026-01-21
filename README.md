# Machine Learning Application

A comprehensive web-based machine learning application built with Streamlit that provides end-to-end data preprocessing, visualization, and model training capabilities.

## 🌟 Features

### Data Management
- **CSV File Upload** - Easy drag-and-drop file upload
- **Automatic Data Detection** - Smart detection of data types and task types
- **Session Management** - Preserves preprocessing across interactions

### Data Exploration
- **Comprehensive Overview**
  - Row/column counts
  - Missing value detection
  - Data type analysis
  - Statistical summaries

- **Advanced Visualizations**
  - Single column histograms (numeric and categorical)
  - All columns visualization
  - Multi-column comparison
  - Correlation heatmaps
  - Box plots for outlier detection

### Data Preprocessing

#### 1. Column Management
- Drop unnecessary columns
- Smart column selection

#### 2. Missing Value Handling
Four powerful approaches:
- **Basic Strategies**: Fill with mean, median, mode, or drop rows
  - Apply to all columns or specific columns
  - Automatic strategy filtering based on data type
- **Explore Patterns**: Group data to understand patterns before filling
  - Grouped statistics (mean, median, std, min, max)
  - Visual representations (box plots, bar charts)
- **Custom Fill**: Fill with user-specified values
  - Numeric or text values
  - Preview before applying
- **Manual Editing**: 
  - View and filter rows with missing values
  - Search and replace functionality
  - Bulk editing capabilities

#### 3. Outlier Detection & Handling
- IQR-based outlier detection
- Visual box plots
- Remove or cap outliers

#### 4. Correlation Analysis
- Correlation matrix
- Interactive heatmap visualization

#### 5. Categorical Encoding
Three encoding methods:
- **Label Encoding**: Automatic encoding with mapping display
- **Ordinal Encoding**: Custom order definition for ordinal data
- **One-Hot Encoding**: With option to drop first category

#### 6. Feature Scaling
- **Standardization**: StandardScaler (mean=0, std=1)
- **Normalization**: MinMaxScaler with custom range

### Machine Learning Models

#### Supported Models
1. **K-Nearest Neighbors (KNN)**
   - Classification and Regression
   - Configurable K, weights, and distance metrics

2. **Naive Bayes**
   - Gaussian, Multinomial, Bernoulli variants
   - Classification only

3. **Decision Tree (C4.5)**
   - Entropy/Gini criterion
   - Configurable depth and split parameters
   - Feature importance visualization

4. **Linear Regression**
   - Standard, Ridge, and Lasso variants
   - Coefficient analysis

5. **Support Vector Machine (SVM)**
   - Multiple kernel options (RBF, Linear, Poly, Sigmoid)
   - Configurable C and gamma parameters
   - Support vector information

6. **Neural Network (MLP)**
   - Customizable architecture (layers and neurons)
   - Multiple activation functions
   - Training progress visualization
   - Loss curves and convergence analysis

#### Model Features
- **Task Type Detection**: Automatic classification vs regression detection
- **Manual Override**: Option to force task type
- **Train/Test Split**: Configurable test set size
- **Comprehensive Metrics**:
  - Classification: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
  - Regression: MSE, RMSE, MAE, R² Score
- **Visualizations**: 
  - Confusion matrices
  - Actual vs Predicted plots
  - Residual plots
  - Feature importance (Decision Tree)
  - Training curves (Neural Network)

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/youceftaleb/machine-learning-app.git
cd machine-learning-app
```

2. **Create virtual environment (recommended)**
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## 📦 Dependencies
```txt
streamlit
pandas
numpy
scikit-learn
seaborn
matplotlib
```

## 🎯 Usage

1. **Start the application**
```bash
streamlit run app.py
```

2. **Access the application**
   - Open your browser
   - Navigate to `http://localhost:8501`

3. **Workflow**
   - Upload your CSV file
   - Explore data with visualizations
   - Preprocess data (handle missing values, encode categories, scale features)
   - Select target column
   - Choose and train ML models
   - Analyze results

## 📁 Project Structure
```
machine-learning-app/
│
├── app.py                      # Main application file
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
│
├── utils/                      # Utility modules
│   ├── __init__.py
│   ├── data_loader.py         # File upload and data loading
│   ├── data_explorer.py       # Data overview and statistics
│   ├── visualizer.py          # Histogram and chart functions
│   ├── preprocessor.py        # All preprocessing operations
│   └── model_ui.py            # Model training interface
│
└── models/                     # ML model implementations
    ├── __init__.py
    ├── base_model.py          # Base model class
    ├── knn.py                 # K-Nearest Neighbors
    ├── naive_bayes.py         # Naive Bayes classifier
    ├── decision_tree.py       # Decision Tree (C4.5)
    ├── linear_regression.py   # Linear Regression
    ├── svm.py                 # Support Vector Machine
    ├── neural_network.py      # Neural Network (MLP)
    ├── model_trainer.py       # Training orchestration
    └── model_evaluator.py     # Performance evaluation
```

## 💡 Tips & Best Practices

### Data Preparation
- Always explore your data before preprocessing
- Use the "Explore Patterns" tab to understand missing value patterns
- Encode categorical variables before training models
- Scale features for distance-based models (KNN, SVM, Neural Networks)

### Model Selection
- Use the auto-detected task type as a starting point
- Override task type if you know better based on domain knowledge
- Start with simpler models (KNN, Decision Tree) before complex ones
- Compare multiple models to find the best performer

### Performance Optimization
- For large datasets, consider dropping unnecessary columns first
- Remove outliers if they're not meaningful for your analysis
- Use appropriate train/test split (20-30% test data is typical)

## 🐛 Troubleshooting

### Common Issues

**Issue**: "No columns to parse from file"
- **Solution**: Make sure your CSV file is not empty and properly formatted

**Issue**: "ufunc 'isnan' not supported"
- **Solution**: Ensure all categorical columns are encoded before training neural networks

**Issue**: Changes lost when uploading new file
- **Solution**: This is expected behavior. Each new file starts fresh. Use the reset button to revert to original data of the current file.

## 🔮 Future Enhancements

Potential features for future versions:
- Model persistence (save/load trained models)
- Batch prediction on new data
- Automated hyperparameter tuning
- Cross-validation support
- More advanced models (Random Forest, XGBoost, etc.)
- Export processed datasets and reports
- Convolutional Neural Networks (CNN) for image data

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 👥 Contributors

- Youcef Taleb - Initial work

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Machine Learning powered by [scikit-learn](https://scikit-learn.org/)
- Data manipulation with [pandas](https://pandas.pydata.org/)
- Visualizations using [matplotlib](https://matplotlib.org/) and [seaborn](https://seaborn.pydata.org/)

## 📧 Contact

For questions, issues, or suggestions, please open an issue on GitHub or contact [youcefusa2@gmail.com].

---

**Happy Machine Learning! 🚀**