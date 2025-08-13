# ==============================================================================
# File: scripts/train_model.py
# Description: The main training script for the MARE engine.
# This version includes the fix for the XGBoost base_score error.
# ==============================================================================
import pandas as pd
import numpy as np
import joblib
import warnings
import os
import sys
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MultiLabelBinarizer
from sklearn.compose import ColumnTransformer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from sentence_transformers import SentenceTransformer
import json
from datetime import datetime

# Add the project root to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.ml_logic import FeatureProcessor, AdaptiveWeightManager

warnings.filterwarnings('ignore')

# Enhanced Configuration for AIGCGS
PROFILE_FEATURES_CONFIG = {
    'numerical_cols': ['age'],
    'categorical_cols': ['gender', 'location', 'economic_status'],
    'text_cols': [
        'educational_detail', 'major_subjects', 'other_courses',
        'interests', 'skills', 'personality_description', 'languages'
    ],
    'multi_choice_text_cols': [
        'skills', 'interests', 'languages', 'educational_detail',
        'major_subjects', 'other_courses'
    ],
    'context_cols': ['location', 'economic_status', 'age', 'gender']
}

TARGET_FEATURES_CONFIG = {
    'target_cols': ['job_title', 'Course']
}

DEPENDENCY_CHAINS = {
    'educational_detail': 'major_subjects',
    'major_subjects': 'skills',
    'skills': 'interests'
}

ADAPTIVE_WEIGHT_CONFIG = {
    'base_weights': {
        'overall_similarity_weight': 0.7,
        'location_match_bonus': 0.15,
        'socioeconomic_adjustment': 0.1,
        'skill_relevance_boost': 0.05
    },
    'context_adjustments': {
        'location': {
            'Rural': {'location_match_bonus': 0.1, 'socioeconomic_adjustment': 0.05},
            'Urban': {'overall_similarity_weight': 0.05, 'skill_relevance_boost': 0.05},
            'Semi-urban': {'location_match_bonus': 0.05, 'overall_similarity_weight': 0.05}
        },
        'economic_status': {
            'Low income': {'socioeconomic_adjustment': 0.15, 'location_match_bonus': 0.05},
            'Middle income': {'overall_similarity_weight': 0.05, 'skill_relevance_boost': 0.05},
            'High income': {'overall_similarity_weight': 0.1, 'skill_relevance_boost': 0.1}
        },
        'age': {
            'young': {'skill_relevance_boost': 0.1, 'overall_similarity_weight': 0.05},
            'mid': {'overall_similarity_weight': 0.1, 'socioeconomic_adjustment': 0.05},
            'senior': {'location_match_bonus': 0.1, 'socioeconomic_adjustment': 0.1}
        }
    }
}

class MARETrainer:
    def __init__(self, config):
        self.config = config
        self.feature_processor = None
        self.adaptive_weight_manager = None
        self.mare_model = None
        self.mlb_encoder = None
        self.sbert_model = None
        self.class_types = None
        
    def initialize_components(self):
        print("Initializing MARE components...")
        self.sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.feature_processor = FeatureProcessor(
            numerical_cols=self.config['numerical_cols'],
            categorical_cols=self.config['categorical_cols'],
            text_cols=self.config['text_cols'],
            context_cols=self.config['context_cols'],
            sbert_model=self.sbert_model
        )
        self.adaptive_weight_manager = AdaptiveWeightManager(
            base_weights=ADAPTIVE_WEIGHT_CONFIG['base_weights'],
            context_adjustments=ADAPTIVE_WEIGHT_CONFIG['context_adjustments']
        )
        print("MARE components initialized successfully.")
    
    def prepare_unified_feature_space(self, historical_df, career_df):
        print("Creating unified feature space...")
        user_aligned = self._align_dataframe_structure(historical_df, is_user_data=True)
        career_aligned = self._align_dataframe_structure(career_df, is_user_data=False)
        combined_df = pd.concat([user_aligned, career_aligned], ignore_index=True)
        self.feature_processor.fit(combined_df)
        user_vectors = self.feature_processor.transform(user_aligned)
        career_vectors = self.feature_processor.transform(career_aligned)
        return user_vectors, career_vectors, user_aligned, career_aligned
    
    def _align_dataframe_structure(self, df, is_user_data=True):
        aligned_df = df.copy()
        all_required_cols = (self.config['numerical_cols'] + self.config['categorical_cols'] + self.config['text_cols'])
        for col in all_required_cols:
            if col not in aligned_df.columns:
                if col in self.config['numerical_cols']: aligned_df[col] = 0
                elif col in self.config['categorical_cols']: aligned_df[col] = 'Unknown'
                else: aligned_df[col] = ''
        if not is_user_data:
            if 'job_title' in aligned_df.columns and 'skills' not in aligned_df.columns:
                aligned_df['skills'] = aligned_df['job_title']
            if 'required_skills' in aligned_df.columns:
                aligned_df['skills'] = aligned_df['required_skills']
        return aligned_df[all_required_cols]
    
    def train_mare_model(self, user_vectors, historical_df):
        print("Training MARE prediction model...")
        target_cols = TARGET_FEATURES_CONFIG['target_cols']
        y_df = historical_df[target_cols].replace('', np.nan)
        y_labels = [[item for item in row if pd.notna(item)] for row in y_df.values]
        self.mlb_encoder = MultiLabelBinarizer()
        y_encoded = self.mlb_encoder.fit_transform(y_labels)
        unique_jobs = set(historical_df['job_title'].dropna().unique())
        unique_courses = set(historical_df['Course'].dropna().unique())
        self.class_types = {'jobs': [], 'courses': []}
        for cls in self.mlb_encoder.classes_:
            if cls in unique_jobs: self.class_types['jobs'].append(cls)
            elif cls in unique_courses: self.class_types['courses'].append(cls)
        
        xgb_params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'use_label_encoder': False,
            'n_estimators': 200,
            'max_depth': 8,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            # --- FIX: Explicitly set base_score to the standard default ---
            'base_score': 0.5
        }
        xgb = XGBClassifier(**xgb_params)
        self.mare_model = MultiOutputClassifier(xgb, n_jobs=-1)
        X_train, X_val, y_train, y_val = train_test_split(user_vectors, y_encoded, test_size=0.2, random_state=42)
        self.mare_model.fit(X_train, y_train)
        y_pred = self.mare_model.predict(X_val)
        accuracy = accuracy_score(y_val, y_pred)
        print(f"MARE Model Training Accuracy: {accuracy:.4f}")
        print("MARE model training completed.")
    
    def generate_enhanced_dependency_map(self, historical_df):
        print("Generating enhanced dependency map...")
        dependency_map = {'all_options': {}}
        all_option_cols = (self.config['categorical_cols'] + self.config['multi_choice_text_cols'])
        for col in all_option_cols:
            if col in self.config['categorical_cols']:
                options = sorted([opt for opt in historical_df[col].unique() if pd.notna(opt)])
            else:
                all_items = historical_df[col].dropna().str.split(', ').explode()
                options = sorted([item.strip() for item in all_items.unique() if item.strip()])
            dependency_map['all_options'][col] = options
        
        for parent_col, child_col in DEPENDENCY_CHAINS.items():
            dependency_map[parent_col] = {}
            parent_items = dependency_map['all_options'].get(parent_col, [])
            for parent_item in parent_items:
                mask = historical_df[parent_col].str.contains(f'\\b{parent_item}\\b', regex=True, na=False)
                child_items_series = historical_df[mask][child_col].dropna().str.split(', ').explode()
                child_options = sorted([item.strip() for item in child_items_series.unique() if item.strip()])
                dependency_map[parent_col][parent_item] = child_options
        return dependency_map
    
    def save_mare_artifacts(self, output_dir, dependency_map, career_aligned, career_vectors):
        print("Saving MARE artifacts...")
        if not os.path.exists(output_dir): os.makedirs(output_dir)
        
        joblib.dump(self.mare_model, os.path.join(output_dir, 'mare_predictive_model.joblib'))
        joblib.dump(self.feature_processor, os.path.join(output_dir, 'mare_feature_processor.joblib'))
        joblib.dump(self.mlb_encoder, os.path.join(output_dir, 'mare_mlb_encoder.joblib'))
        joblib.dump(self.adaptive_weight_manager, os.path.join(output_dir, 'mare_weight_manager.joblib'))
        joblib.dump(dependency_map, os.path.join(output_dir, 'enhanced_ui_dependency_map.joblib'))
        joblib.dump(self.class_types, os.path.join(output_dir, 'mare_class_types.joblib'))
        joblib.dump(career_aligned, os.path.join(output_dir, 'career_data_aligned.joblib'))
        joblib.dump(career_vectors, os.path.join(output_dir, 'career_vectors.joblib'))
        
        config_data = {
            'profile_features_config': PROFILE_FEATURES_CONFIG,
            'adaptive_weight_config': ADAPTIVE_WEIGHT_CONFIG,
            'training_timestamp': datetime.now().isoformat(),
            'mare_version': '1.0.0'
        }
        with open(os.path.join(output_dir, 'mare_config.json'), 'w') as f:
            json.dump(config_data, f, indent=2)
        print(f"All MARE artifacts saved to {output_dir}")

def main():
    print("=" * 80)
    print("Starting AIGCGS MARE Training Pipeline")
    print("=" * 80)
    data_dir = 'data'
    output_dir = 'models'
    try:
        historical_df = pd.read_csv(os.path.join(data_dir, '1student_job_dataset1k.csv'))
        career_df = pd.read_csv(os.path.join(data_dir, '1realistic_job_dataset.csv'))
        
        trainer = MARETrainer(PROFILE_FEATURES_CONFIG)
        trainer.initialize_components()
        
        user_vectors, career_vectors, user_aligned, career_aligned = trainer.prepare_unified_feature_space(historical_df, career_df)
        trainer.train_mare_model(user_vectors, historical_df)
        dependency_map = trainer.generate_enhanced_dependency_map(historical_df)
        trainer.save_mare_artifacts(output_dir, dependency_map, career_aligned, career_vectors)
        
        print("\n" + "=" * 80)
        print("AIGCGS MARE Training Pipeline Completed Successfully!")
        print("=" * 80)
    except Exception as e:
        print(f"ERROR in MARE training pipeline: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
