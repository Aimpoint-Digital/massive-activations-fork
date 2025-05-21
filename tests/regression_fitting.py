import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.inspection import PartialDependenceDisplay
from xgboost import XGBRegressor
import seaborn as sns
import shap

# Set style
# plt.style.use('seaborn-darkgrid')

def prepare_log_data(df, target_col):
    """Prepare data with log transformation"""
    # Check for negative values
    if (df[target_col] < 0).any():
        raise ValueError(f"{target_col} contains negative values, cannot apply log transform")
    
    # Apply log1p transformation
    y_log = np.log1p(df[target_col])
    
    return y_log


def create_enhanced_features(df):
    """Create engineered features based on domain knowledge"""
    X = df.copy()
    
    # Original features
    feature_cols = [
        'layer_index_norm', 'hidden_size', 'intermediate_size',
        'num_hidden_layers', 'num_attention_heads', 'rotary_emb_base', 'rotary_pct'
    ]
    
    # Polynomial features for layer_index_norm (important predictor)
    X['layer_idx_squared'] = X['layer_index_norm'] ** 2
    X['layer_idx_cubed'] = X['layer_index_norm'] ** 3
    X['layer_idx_sqrt'] = np.sqrt(X['layer_index_norm'])
    
    # Interaction terms
    X['hidden_intermediate_ratio'] = X['hidden_size'] / X['intermediate_size']
    X['attention_per_hidden'] = X['num_attention_heads'] / X['hidden_size']
    X['layer_depth_interaction'] = X['layer_index_norm'] * X['num_hidden_layers']
    
    # Log transformations of large features
    X['log_hidden_size'] = np.log(X['hidden_size'])
    X['log_intermediate_size'] = np.log(X['intermediate_size'])
    X['log_rotary_base'] = np.log(X['rotary_emb_base'])
    
    # Position encoding features
    X['rotary_position_product'] = X['rotary_emb_base'] * X['rotary_pct']
    X['layer_position_code'] = X['layer_index_norm'] * X['rotary_pct']
    
    # One-hot encode model (if present)
    if 'model' in X.columns:
        model_dummies = pd.get_dummies(X['model'], prefix='model')
        X = pd.concat([X, model_dummies], axis=1)
        X = X.drop('model', axis=1)
    
    return X


def evaluate_models(X_train, y_train, X_test, y_test, param_name):
    """Evaluate multiple models and return the best one"""
    
    models = {
        #'LinearRegression': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.1),
        'RandomForest': RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        ),
        'GradientBoosting': GradientBoostingRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42
        ),
        'XGBoost': XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0.1,
            random_state=42
        )
    }
    
    results = {}
    best_model = None
    best_score = -np.inf
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nEvaluating models for {param_name} (log-transformed):")
    print("-" * 50)
    
    for name, model in models.items():
        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
        cv_score_mean = np.mean(cv_scores)
        cv_score_std = np.std(cv_scores)
        
        # Fit on full training set
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)
        
        # Metrics
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        
        results[name] = {
            'cv_score': cv_score_mean,
            'cv_std': cv_score_std,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'test_mae': test_mae,
            'test_rmse': test_rmse,
            'model': model,
            'scaler': scaler
        }
        
        print(f"{name:20} CV R²: {cv_score_mean:.4f}±{cv_score_std:.4f}, "
              f"Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f}")
        
        # Track best model
        if cv_score_mean > best_score:
            best_score = cv_score_mean
            best_model = name
    
    return results, best_model


def plot_predictions(y_test, y_pred, y_test_original, y_pred_original, param_name):
    """Plot predictions in both log and original scale"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Log scale plot
    ax1.scatter(y_test, y_pred, alpha=0.6, label='Predictions')
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect prediction')
    ax1.set_xlabel(f'Actual log1p({param_name})')
    ax1.set_ylabel(f'Predicted log1p({param_name})')
    ax1.set_title(f'Log-scale Predictions')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Calculate R² for log scale
    r2_log = r2_score(y_test, y_pred)
    ax1.text(0.05, 0.95, f'R² = {r2_log:.4f}', transform=ax1.transAxes, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    # Original scale plot
    ax2.scatter(y_test_original, y_pred_original, alpha=0.6, label='Predictions')
    min_val = min(y_test_original.min(), y_pred_original.min())
    max_val = max(y_test_original.max(), y_pred_original.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect prediction')
    ax2.set_xlabel(f'Actual {param_name}')
    ax2.set_ylabel(f'Predicted {param_name}')
    ax2.set_title(f'Original Scale Predictions')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Use log scale if range is large
    if max_val / (min_val + 1e-10) > 100:
        ax2.set_xscale('log')
        ax2.set_yscale('log')
    
    # Calculate R² for original scale
    r2_original = r2_score(y_test_original, y_pred_original)
    ax2.text(0.05, 0.95, f'R² = {r2_original:.4f}', transform=ax2.transAxes,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(f'{param_name}_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return r2_log, r2_original


def plot_feature_importance(model, feature_names, param_name):
    """Plot feature importance for tree-based models"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:15]  # Top 15 features
        
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(indices)), importances[indices])
        plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.title(f'Feature Importance for {param_name}')
        plt.ylabel('Importance')
        plt.tight_layout()
        plt.savefig(f'{param_name}_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()


def analyze_residuals(y_test, y_pred, param_name):
    """Analyze prediction residuals"""
    residuals = y_test - y_pred
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Residuals vs predicted
    ax1.scatter(y_pred, residuals, alpha=0.6)
    ax1.axhline(y=0, color='r', linestyle='--')
    ax1.set_xlabel('Predicted Values')
    ax1.set_ylabel('Residuals')
    ax1.set_title('Residuals vs Predicted')
    ax1.grid(True, alpha=0.3)
    
    # Residual distribution
    ax2.hist(residuals, bins=30, edgecolor='black')
    ax2.set_xlabel('Residuals')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Residual Distribution')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{param_name}_residuals.png', dpi=300, bbox_inches='tight')
    plt.show()


def shap_analysis(model, X_train, X_test, feature_names, param_name, model_type):
    """Perform SHAP analysis for model interpretability"""
    print(f"\nPerforming SHAP analysis for {param_name}...")
    
    # Create SHAP explainer based on model type
    if model_type in ['RandomForest', 'GradientBoosting', 'XGBoost']:
        explainer = shap.TreeExplainer(model)
    else:
        # For linear models or others, use KernelExplainer (slower but more general)
        background = shap.sample(X_train, 100)  # Sample background data
        explainer = shap.KernelExplainer(model.predict, background)
    
    # Calculate SHAP values
    shap_values = explainer.shap_values(X_test)
    
    # Summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    plt.title(f'SHAP Summary Plot - {param_name}')
    plt.tight_layout()
    plt.savefig(f'{param_name}_shap_summary.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Feature importance bar plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, 
                     plot_type="bar", show=False)
    plt.title(f'SHAP Feature Importance - {param_name}')
    plt.tight_layout()
    plt.savefig(f'{param_name}_shap_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Dependence plots for top features
    feature_importance = np.abs(shap_values).mean(axis=0)
    top_features_idx = np.argsort(feature_importance)[::-1][:4]  # Top 4 features
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    for idx, feat_idx in enumerate(top_features_idx):
        shap.dependence_plot(feat_idx, shap_values, X_test, 
                           feature_names=feature_names, ax=axes[idx], show=False)
        axes[idx].set_title(f'SHAP Dependence: {feature_names[feat_idx]}')
    
    plt.suptitle(f'SHAP Dependence Plots - {param_name}')
    plt.tight_layout()
    plt.savefig(f'{param_name}_shap_dependence.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return shap_values


def plot_partial_dependence(model, X_train, feature_names, param_name):
    """Plot partial dependence plots for top features"""
    print(f"\nCreating Partial Dependence Plots for {param_name}...")
    
    # For tree-based models, get feature importance
    if hasattr(model, 'feature_importances_'):
        feature_importance = model.feature_importances_
        top_features_idx = np.argsort(feature_importance)[::-1][:4]  # Top 4 features
    else:
        # For linear models, use coefficient magnitude
        top_features_idx = [0, 1, 2, 3]  # Use first 4 features
    
    # Create partial dependence plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    for idx, feat_idx in enumerate(top_features_idx):
        PartialDependenceDisplay.from_estimator(
            model, X_train, [feat_idx], ax=axes[idx],
            feature_names=feature_names
        )
        axes[idx].set_title(f'Partial Dependence: {feature_names[feat_idx]}')
    
    plt.suptitle(f'Partial Dependence Plots - {param_name}')
    plt.tight_layout()
    plt.savefig(f'{param_name}_partial_dependence.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create 2D partial dependence for top 2 features interaction
    if len(top_features_idx) >= 2:
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        PartialDependenceDisplay.from_estimator(
            model, X_train, [(top_features_idx[0], top_features_idx[1])],
            ax=ax, feature_names=feature_names
        )
        plt.title(f'2D Partial Dependence - {param_name}')
        plt.tight_layout()
        plt.savefig(f'{param_name}_2d_partial_dependence.png', dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Main pipeline for log-transformed parameter prediction"""
    
    # Load data
    df = pd.read_csv("fitted_param_dataset.csv")
    df = df.drop(columns=["hidden_act", "model"])
    
    # Parameters to model (excluding param_d due to negative values)
    target_params = ['param_a', 'param_b', 'param_c', 'param_f', 'param_d']
    
    # Results storage
    all_results = {}
    
    # Summary plot setup
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    for idx, param in enumerate(target_params):
        print(f"\n{'='*60}")
        print(f"Processing {param}")
        print('='*60)
        
        try:
            # Prepare log-transformed target
            if param != 'param_d':
                y_log = prepare_log_data(df, param)
            else:
                y_log = df['param_d'].values
            
            # Create enhanced features
            X = create_enhanced_features(df.drop(columns=['param_a', 'param_b', 'param_c', 'param_f', 'param_d']))
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_log, test_size=0.2, random_state=42
            )
            
            # Also split original values for evaluation
            y_original = df[param].values
            _, _, y_train_original, y_test_original = train_test_split(
                X, y_original, test_size=0.2, random_state=42
            )
            
            # Evaluate models
            results, best_model_name = evaluate_models(X_train, y_train, X_test, y_test, param)
            
            # Get best model
            best_model_info = results[best_model_name]
            model = best_model_info['model']
            scaler = best_model_info['scaler']
            
            # Make predictions
            X_test_scaled = scaler.transform(X_test)
            y_pred_log = model.predict(X_test_scaled)
            
            # Convert predictions back to original scale
            if param != 'param_d':
                y_pred_original = np.expm1(y_pred_log)
            else:
                y_pred_original = y_pred_log
            
            # Plot predictions
            r2_log, r2_original = plot_predictions(
                y_test, y_pred_log, y_test_original, y_pred_original, param
            )
            
            # Feature importance (for tree-based models)
            feature_names = X.columns.tolist()
            plot_feature_importance(model, feature_names, param)
            
            # Analyze residuals
            analyze_residuals(y_test, y_pred_log, param)
            
            # SHAP analysis
            X_train_scaled = scaler.transform(X_train)
            shap_values = shap_analysis(model, X_train_scaled, X_test_scaled, 
                                      feature_names, param, best_model_name)
            
            # Partial dependence plots
            plot_partial_dependence(model, X_train_scaled, feature_names, param)
            
            # Store results
            all_results[param] = {
                'best_model': best_model_name,
                'r2_log': r2_log,
                'r2_original': r2_original,
                'model_results': results,
                'shap_values': shap_values
            }
            
            # Add to summary plot
            ax = axes[idx]
            model_names = list(results.keys())
            test_r2s = [results[m]['test_r2'] for m in model_names]
            
            bars = ax.bar(model_names, test_r2s)
            ax.set_title(f'{param} Model Comparison (Log Scale)')
            ax.set_ylabel('Test R² Score')
            ax.set_xticklabels(model_names, rotation=45, ha='right')
            ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # Highlight best model
            best_idx = model_names.index(best_model_name)
            bars[best_idx].set_color('green')
            
        except Exception as e:
            print(f"Error processing {param}: {e}")
            continue
    
    plt.tight_layout()
    plt.savefig('model_comparison_summary.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print final summary
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    
    for param, result in all_results.items():
        print(f"\n{param}:")
        print(f"  Best Model: {result['best_model']}")
        print(f"  R² (log scale): {result['r2_log']:.4f}")
        print(f"  R² (original scale): {result['r2_original']:.4f}")
    
    return all_results


if __name__ == "__main__":
    results = main()
    print("\nAnalysis complete!")