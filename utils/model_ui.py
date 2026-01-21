import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from models.model_trainer import ModelTrainer

def visualize_network_architecture(n_inputs, hidden_layers, n_outputs):
    """Visualize neural network architecture"""
    layers = [n_inputs] + list(hidden_layers) + [n_outputs]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Calculate positions
    max_neurons = max(layers)
    layer_spacing = 2.0
    
    for i, layer_size in enumerate(layers):
        x = i * layer_spacing
        
        # Vertical spacing for neurons in this layer
        y_positions = np.linspace(0, max_neurons-1, layer_size)
        
        # Draw neurons
        for y in y_positions:
            if i == 0:
                color = '#3498db'  # Blue for input
                label = 'Input' if y == y_positions[0] else ''
            elif i == len(layers) - 1:
                color = '#e74c3c'  # Red for output
                label = 'Output' if y == y_positions[0] else ''
            else:
                color = '#2ecc71'  # Green for hidden
                label = f'Hidden {i}' if y == y_positions[0] else ''
            
            circle = plt.Circle((x, y), 0.3, color=color, ec='black', linewidth=2, label=label)
            ax.add_patch(circle)
            
            # Draw connections to next layer
            if i < len(layers) - 1:
                next_y_positions = np.linspace(0, max_neurons-1, layers[i+1])
                for next_y in next_y_positions:
                    ax.plot([x + 0.3, (i+1) * layer_spacing - 0.3], 
                           [y, next_y], 
                           'k-', alpha=0.2, linewidth=0.5)
        
        # Layer labels
        if i == 0:
            ax.text(x, -1, f'Input\n({layer_size})', 
                   ha='center', va='top', fontsize=10, fontweight='bold')
        elif i == len(layers) - 1:
            ax.text(x, -1, f'Output\n({layer_size})', 
                   ha='center', va='top', fontsize=10, fontweight='bold')
        else:
            ax.text(x, -1, f'Hidden {i}\n({layer_size})', 
                   ha='center', va='top', fontsize=10, fontweight='bold')
    
    # Remove duplicate labels in legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper right')
    
    ax.set_xlim(-0.5, (len(layers)-1) * layer_spacing + 0.5)
    ax.set_ylim(-2, max_neurons)
    ax.axis('off')
    ax.set_title('Neural Network Architecture', fontsize=14, fontweight='bold', pad=20)
    
    st.pyplot(fig)
    plt.close()

def show_model_section(df, feature_columns, target_column):
    """Display model training interface"""
    st.header("🤖 Machine Learning Models")
    
    # Initialize trainer
    trainer = ModelTrainer(df, feature_columns, target_column)
    
    st.subheader("Task Configuration")
    
    col1, col2 = st.columns([2, 3])
    
    with col1:
        # Show auto-detected task type
        st.info(f"Detected task type: **{trainer.task_type.upper()}**")
    
        # Get target column info for context
        unique_count = df[target_column].nunique()
        total_count = len(df[target_column])
        unique_ratio = unique_count / total_count
        
        st.caption(f"Unique values: {unique_count} / {total_count} ({unique_ratio:.1%})")
    
    with col2:
        # Manual override option
        task_override = st.radio(
            "Task Type:",
            ["Use Auto-Detection", "Classification", "Regression"],
            key="task_override",
            horizontal=True
        )
        
        # Apply override if selected
        if task_override == "Classification":
            trainer.task_type = 'classification'
            if task_override != "Use Auto-Detection":
                st.success("✓ Overridden to Classification")
        elif task_override == "Regression":
            trainer.task_type = 'regression'
            if task_override != "Use Auto-Detection":
                st.success("✓ Overridden to Regression")
    
    st.markdown("---")
    # Test size selection
    test_size = st.slider("Test set size (%)", 10, 50, 20) / 100
    
    # Model selection
    st.subheader("Select Model to Train")
    
    if trainer.task_type == 'classification':
        available_models = ["KNN", "Naive Bayes", "Decision Tree", "SVM", "Neural Network"]
    else:
        available_models = ["KNN", "Linear Regression", "Decision Tree", "SVM", "Neural Network"]
    
    model_choice = st.selectbox("Choose a model:", available_models)
    
    # Model-specific parameters
    model = None
    
    if model_choice == "KNN":
        st.subheader("KNN Parameters")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            n_neighbors = st.number_input("Number of neighbors (K)", 1, 50, 5)
        with col2:
            weights = st.selectbox("Weights", ["uniform", "distance"])
        with col3:
            metric = st.selectbox("Distance metric", ["minkowski", "euclidean", "manhattan"])
        
        if st.button("Train KNN Model"):
            with st.spinner("Training KNN..."):
                model = trainer.get_knn_model(n_neighbors, weights, metric)
                results = trainer.train_and_evaluate(model, test_size)
                display_results(results, trainer.task_type, feature_columns)
    
    elif model_choice == "Naive Bayes":
        st.subheader("Naive Bayes Parameters")
        col1, col2 = st.columns(2)
        
        with col1:
            nb_type = st.selectbox("Type", ["gaussian", "multinomial", "bernoulli"])
        with col2:
            alpha = st.number_input("Alpha (smoothing)", 0.0, 10.0, 1.0, 0.1)
        
        if st.button("Train Naive Bayes Model"):
            with st.spinner("Training Naive Bayes..."):
                model = trainer.get_naive_bayes_model(nb_type, alpha)
                if model:
                    results = trainer.train_and_evaluate(model, test_size)
                    display_results(results, trainer.task_type, feature_columns)
    
    elif model_choice == "Decision Tree":
        st.subheader("Decision Tree Parameters")
        col1, col2 = st.columns(2)
        
        with col1:
            if trainer.task_type == 'classification':
                criterion = st.selectbox("Criterion", ["entropy", "gini"])
            else:
                criterion = "squared_error"
                st.info("Using squared_error criterion for regression")
            
            max_depth = st.number_input("Max depth (0 = no limit)", 0, 50, 0)
            max_depth = None if max_depth == 0 else max_depth
        
        with col2:
            min_samples_split = st.number_input("Min samples split", 2, 20, 2)
            min_samples_leaf = st.number_input("Min samples leaf", 1, 20, 1)
        
        if st.button("Train Decision Tree Model"):
            with st.spinner("Training Decision Tree..."):
                model = trainer.get_decision_tree_model(criterion, max_depth, min_samples_split, min_samples_leaf)
                results = trainer.train_and_evaluate(model, test_size)
                display_results(results, trainer.task_type, feature_columns)
                
                # Show feature importance
                if hasattr(results['model'], 'get_feature_importance'):
                    st.subheader("Feature Importance")
                    importance = results['model'].get_feature_importance(feature_columns)
                    importance_df = pd.DataFrame(importance.items(), columns=['Feature', 'Importance'])
                    importance_df = importance_df.sort_values('Importance', ascending=False)
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.barh(importance_df['Feature'], importance_df['Importance'])
                    ax.set_xlabel('Importance')
                    ax.set_title('Feature Importance')
                    st.pyplot(fig)
                    plt.close()
    
    elif model_choice == "Linear Regression":
        st.subheader("Linear Regression Parameters")
        col1, col2 = st.columns(2)
        
        with col1:
            regularization = st.selectbox("Regularization", ["none", "ridge", "lasso"])
        with col2:
            if regularization != "none":
                alpha = st.number_input("Alpha (regularization strength)", 0.01, 10.0, 1.0, 0.01)
            else:
                alpha = 1.0
        
        if st.button("Train Linear Regression Model"):
            with st.spinner("Training Linear Regression..."):
                model = trainer.get_linear_regression_model(regularization, alpha)
                if model:
                    results = trainer.train_and_evaluate(model, test_size)
                    display_results(results, trainer.task_type, feature_columns)
                    
                    # Show coefficients
                    st.subheader("Model Coefficients")
                    coefficients = results['model'].get_coefficients(feature_columns)
                    coef_df = pd.DataFrame(coefficients.items(), columns=['Feature', 'Coefficient'])
                    st.dataframe(coef_df)
    
    elif model_choice == "SVM":
        st.subheader("SVM Parameters")
        col1, col2 = st.columns(2)
        
        with col1:
            kernel = st.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"])
            C = st.number_input("C (regularization parameter)", 0.01, 100.0, 1.0, 0.1)
        
        with col2:
            gamma = st.selectbox("Gamma", ["scale", "auto"])
            if kernel == "poly":
                degree = st.number_input("Degree (for poly kernel)", 2, 10, 3)
            else:
                degree = 3
        
        if st.button("Train SVM Model"):
            with st.spinner("Training SVM..."):
                model = trainer.get_svm_model(kernel, C, gamma, degree)
                results = trainer.train_and_evaluate(model, test_size)
                display_results(results, trainer.task_type, feature_columns)
                
                # Show support vectors info
                if hasattr(results['model'], 'get_support_vectors_info'):
                    st.subheader("Support Vectors Information")
                    sv_info = results['model'].get_support_vectors_info()
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Total Support Vectors", sv_info['n_support_vectors'])
                    with col2:
                        if sv_info['support_vectors_per_class'] is not None:
                            st.write("Support Vectors per Class:")
                            st.write(sv_info['support_vectors_per_class'])
    
    elif model_choice == "Neural Network":
        st.subheader("Neural Network Parameters")
        
        # Architecture
        st.write("**Network Architecture:**")
        n_hidden_layers = st.number_input("Number of hidden layers", 1, 5, 1)
        
        hidden_layers = []
        cols = st.columns(n_hidden_layers)
        for i in range(n_hidden_layers):
            with cols[i]:
                neurons = st.number_input(f"Layer {i+1} neurons", 10, 500, 100, key=f"neurons_{i}")
                hidden_layers.append(neurons)
        
        hidden_layers = tuple(hidden_layers)
        
        # Visualize architecture before training
        st.write("**Network Structure Preview:**")
        visualize_network_architecture(len(feature_columns), hidden_layers, 
                                      1 if trainer.task_type == 'regression' else len(df[target_column].unique()))
        
        # Other parameters
        col1, col2, col3 = st.columns(3)
        
        with col1:
            activation = st.selectbox("Activation function", ["relu", "tanh", "logistic"])
        with col2:
            solver = st.selectbox("Solver", ["adam", "sgd", "lbfgs"])
        with col3:
            learning_rate = st.number_input("Learning rate", 0.0001, 0.1, 0.001, 0.0001, format="%.4f")
        
        max_iter = st.number_input("Max iterations", 50, 1000, 200, 50)
        
        if st.button("Train Neural Network Model"):
            with st.spinner("Training Neural Network..."):
                model = trainer.get_neural_network_model(hidden_layers, activation, solver, learning_rate, max_iter)
                results = trainer.train_and_evaluate(model, test_size)
                
                # Check if training was successful
                if results is not None:
                    display_results(results, trainer.task_type, feature_columns)
                    
                    # Show training info
                    if hasattr(results['model'], 'get_training_info'):
                        st.subheader("📊 Training Information")
                        train_info = results['model'].get_training_info()
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Iterations", train_info['n_iterations'])
                        with col2:
                            st.metric("Total Layers", train_info['n_layers'])
                        with col3:
                            st.metric("Output Neurons", train_info['n_outputs'])
                        
                        # Enhanced training visualization
                        if 'loss_curve' in train_info:
                            st.subheader("📈 Training Progress")
                            
                            # Create two columns for side-by-side plots
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                # Loss curve
                                fig, ax = plt.subplots(figsize=(8, 6))
                                iterations = range(1, len(train_info['loss_curve']) + 1)
                                ax.plot(iterations, train_info['loss_curve'], 
                                       linewidth=2, color='#e74c3c', label='Training Loss')
                                
                                # Add validation scores if available
                                if 'validation_scores' in train_info:
                                    ax.plot(iterations, train_info['validation_scores'], 
                                           linewidth=2, color='#3498db', label='Validation Score',
                                           linestyle='--')
                                
                                ax.set_xlabel('Iteration', fontsize=12)
                                ax.set_ylabel('Loss / Score', fontsize=12)
                                ax.set_title('Training Progress Over Time', fontsize=14, fontweight='bold')
                                ax.legend(loc='best')
                                ax.grid(True, alpha=0.3, linestyle='--')
                                
                                # Highlight best iteration
                                best_iter = np.argmin(train_info['loss_curve'])
                                ax.axvline(x=best_iter+1, color='green', linestyle=':', 
                                          alpha=0.5, label=f'Best (iter {best_iter+1})')
                                ax.legend(loc='best')
                                
                                st.pyplot(fig)
                                plt.close()
                            
                            with col2:
                                # Loss improvement rate (derivative)
                                fig, ax = plt.subplots(figsize=(8, 6))
                                loss_diff = np.diff(train_info['loss_curve'])
                                iterations_diff = range(2, len(train_info['loss_curve']) + 1)
                                
                                ax.plot(iterations_diff, loss_diff, 
                                       linewidth=2, color='#9b59b6', alpha=0.7)
                                ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
                                ax.fill_between(iterations_diff, loss_diff, 0, 
                                               where=(np.array(loss_diff) < 0), 
                                               alpha=0.3, color='green', label='Improvement')
                                ax.fill_between(iterations_diff, loss_diff, 0, 
                                               where=(np.array(loss_diff) >= 0), 
                                               alpha=0.3, color='red', label='Degradation')
                                
                                ax.set_xlabel('Iteration', fontsize=12)
                                ax.set_ylabel('Loss Change', fontsize=12)
                                ax.set_title('Learning Rate (Loss Improvement)', fontsize=14, fontweight='bold')
                                ax.legend(loc='best')
                                ax.grid(True, alpha=0.3, linestyle='--')
                                
                                st.pyplot(fig)
                                plt.close()
                            
                            # Training statistics
                            st.subheader("📊 Training Statistics")
                            loss_curve = train_info['loss_curve']
                            
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Initial Loss", f"{loss_curve[0]:.4f}")
                            with col2:
                                st.metric("Final Loss", f"{loss_curve[-1]:.4f}")
                            with col3:
                                improvement = ((loss_curve[0] - loss_curve[-1]) / loss_curve[0]) * 100
                                st.metric("Improvement", f"{improvement:.2f}%")
                            with col4:
                                st.metric("Best Loss", f"{min(loss_curve):.4f}")
                            
                            # Convergence analysis
                            if len(loss_curve) >= 10:
                                last_10_std = np.std(loss_curve[-10:])
                                if last_10_std < 0.001:
                                    st.success("✅ Model converged successfully (loss stabilized)")
                                elif last_10_std < 0.01:
                                    st.info("ℹ️ Model is converging (loss nearly stable)")
                                else:
                                    st.warning("⚠️ Model may need more iterations (loss still changing)")
                else:
                    st.warning("⚠️ Model training was not completed due to data validation errors.")
def display_results(results, task_type, feature_columns):
    """Display model results"""
    st.success("✓ Model trained successfully!")
    
    # Model info
    model_info = results['model'].get_model_info()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Model", model_info['name'])
    with col2:
        st.metric("Train Size", model_info['train_size'])
    with col3:
        st.metric("Test Size", model_info['test_size'])
    
    # Metrics
    st.subheader("Performance Metrics")
    
    if task_type == 'classification':
        # Classification metrics
        metrics_df = pd.DataFrame([results['metrics']]).T
        metrics_df.columns = ['Score']
        st.dataframe(metrics_df.style.format("{:.4f}"))
        
        # Confusion Matrix
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        st.pyplot(fig)
        plt.close()
        
        # Classification Report
        st.subheader("Detailed Classification Report")
        report_df = pd.DataFrame(results['classification_report']).transpose()
        st.dataframe(report_df.style.format("{:.4f}"))
    
    else:
        # Regression metrics
        metrics_df = pd.DataFrame([results['metrics']]).T
        metrics_df.columns = ['Score']
        st.dataframe(metrics_df.style.format("{:.4f}"))
        
        # Actual vs Predicted plot
        st.subheader("Actual vs Predicted")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(results['model'].y_test, results['predictions'], alpha=0.5,label="Predicted vs Actual")
        ax.plot([results['model'].y_test.min(), results['model'].y_test.max()], 
                [results['model'].y_test.min(), results['model'].y_test.max()], 
                'r--', lw=2,label="Perfect Prediction (y = x)")
        ax.set_xlabel('Actual Values')
        ax.set_ylabel('Predicted Values')
        ax.set_title('Actual vs Predicted Values')
        ax.grid(True, alpha=0.3)

        ax.legend()
        st.pyplot(fig)
        plt.close()
        
        # Residual plot
        st.subheader("Residual Plot")
        residuals = results['model'].y_test - results['predictions']
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(results['predictions'], residuals, alpha=0.5)
        ax.axhline(y=0, color='r', linestyle='--', lw=2)
        ax.set_xlabel('Predicted Values')
        ax.set_ylabel('Residuals')
        ax.set_title('Residual Plot')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close()