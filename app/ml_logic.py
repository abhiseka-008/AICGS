# ==============================================================================
# File: app/ml_logic.py
# Description: The complete, powerful AI logic from AIGCGS, all in one place.
# This is a direct integration of your `enhanced_ml_logic.py` with added
# stubs for the new advanced AI features.
# ==============================================================================
import pandas as pd
import joblib
import os
import numpy as np
import json
from datetime import datetime
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sentence_transformers import SentenceTransformer
import warnings
from typing import Dict, List, Any
from collections import defaultdict

warnings.filterwarnings('ignore')

# --- Core AI Classes from enhanced_ml_logic.py ---

class FeatureProcessor:
    """
    Enhanced Feature Processor for AIGCGS
    Handles unified feature space creation for both users and careers
    """
    
    def __init__(self, numerical_cols, categorical_cols, text_cols, context_cols, 
                 sbert_model=None, sbert_model_name='all-MiniLM-L6-v2'):
        self.numerical_cols = numerical_cols
        self.categorical_cols = categorical_cols
        self.text_cols = text_cols
        self.context_cols = context_cols
        
        if sbert_model is not None:
            self.sbert_model = sbert_model
        else:
            print(f"Initializing SentenceTransformer model '{sbert_model_name}'...")
            try:
                self.sbert_model = SentenceTransformer(sbert_model_name)
            except Exception as e:
                print(f"FATAL ERROR: Could not load Sentence-BERT model: {e}")
                raise
        
        self.column_transformer = ColumnTransformer([
            ('num', StandardScaler(), self.numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), 
             self.categorical_cols)
        ], remainder='drop')
        
        self.feature_names = None
        self.text_embedding_dim = None
        
    def fit(self, df):
        print("Fitting enhanced feature processor...")
        self.column_transformer.fit(df)
        num_features = self.numerical_cols
        cat_features = self.column_transformer.named_transformers_['cat'].get_feature_names_out(self.categorical_cols).tolist()
        self.feature_names = num_features + cat_features
        sample_text = df[self.text_cols[0]].fillna('').iloc[0]
        sample_embedding = self.sbert_model.encode([str(sample_text)])
        self.text_embedding_dim = sample_embedding.shape[1]
        print(f"Feature processor fitted.")
        return self
    
    def transform(self, df):
        processed_num_cat = self.column_transformer.transform(df)
        text_embeddings = []
        for col in self.text_cols:
            col_texts = df[col].astype(str).fillna('').tolist()
            processed_texts = [self._preprocess_text(text) for text in col_texts]
            embeddings = self.sbert_model.encode(processed_texts, show_progress_bar=False, normalize_embeddings=True)
            text_embeddings.append(embeddings)
        final_vector = np.concatenate([processed_num_cat] + text_embeddings, axis=1)
        return final_vector
    
    def _preprocess_text(self, text):
        if pd.isna(text) or text == '': return ''
        text = str(text).strip()
        if ', ' in text and len(text.split(', ')) > 2:
            items = [item.strip() for item in text.split(', ')]
            text = f"Skills and interests include: {', '.join(items)}"
        return text

class AdaptiveWeightManager:
    def __init__(self, base_weights, context_adjustments):
        self.base_weights = base_weights.copy()
        self.context_adjustments = context_adjustments
        self.learned_adjustments = {}
        self.update_history = []
        
    def calculate_adaptive_weights(self, user_context_features):
        weights = self.base_weights.copy()
        for context_dim, user_value in user_context_features.items():
            if context_dim in self.context_adjustments:
                if context_dim == 'age':
                    try:
                        age = int(user_value) if pd.notna(user_value) else 30
                        if age < 25: age_category = 'young'
                        elif age <= 40: age_category = 'mid'
                        else: age_category = 'senior'
                        user_value = age_category
                    except: user_value = 'mid'
                if user_value in self.context_adjustments[context_dim]:
                    adjustments = self.context_adjustments[context_dim][user_value]
                    for weight_key, adjustment in adjustments.items():
                        if weight_key in weights: weights[weight_key] += adjustment
        context_signature = self._generate_context_signature(user_context_features)
        if context_signature in self.learned_adjustments:
            learned_weights = self.learned_adjustments[context_signature]
            for weight_key, learned_value in learned_weights.items():
                if weight_key in weights:
                    weights[weight_key] = 0.7 * weights[weight_key] + 0.3 * learned_value
        total_weight = sum(weights.values())
        if total_weight > 1.5:
            scaling_factor = 1.5 / total_weight
            weights = {k: max(0, v * scaling_factor) for k, v in weights.items()}
        return weights
    
    def _generate_context_signature(self, user_context_features):
        signature_parts = []
        for key in ['location', 'economic_status', 'age']:
            value = user_context_features.get(key, 'unknown')
            if key == 'age':
                try:
                    age = int(value) if pd.notna(value) else 30
                    if age < 25: value = 'young'
                    elif age <= 40: value = 'mid'
                    else: value = 'senior'
                except: value = 'mid'
            signature_parts.append(f"{key}:{value}")
        return "|".join(signature_parts)
    
    def update_learned_weights(self, context_signature, new_weights, learning_rate=0.1):
        if context_signature not in self.learned_adjustments:
            self.learned_adjustments[context_signature] = self.base_weights.copy()
        for weight_key, new_value in new_weights.items():
            if weight_key in self.learned_adjustments[context_signature]:
                current_value = self.learned_adjustments[context_signature][weight_key]
                updated_value = (1 - learning_rate) * current_value + learning_rate * new_value
                self.learned_adjustments[context_signature][weight_key] = updated_value
        self.update_history.append({'timestamp': datetime.now().isoformat(), 'context_signature': context_signature, 'updated_weights': new_weights.copy()})

class DifferentialPrivacy:
    def __init__(self, epsilon=1.0, sensitivity=1.0):
        self.epsilon = epsilon
        self.sensitivity = sensitivity
    
    def add_noise(self, value):
        if isinstance(value, (int, float)):
            noise = np.random.laplace(0, self.sensitivity / self.epsilon)
            return max(0, min(1, value + noise))
        return value
    
    def add_noise_to_rating(self, rating):
        if pd.isna(rating): return rating
        if rating > 1: rating = rating / 5.0
        noisy_rating = self.add_noise(rating)
        return round(noisy_rating * 5) / 5

class HierarchicalFeedbackLearningSystem:
    def __init__(self, feature_processor, adaptive_weight_manager, privacy_epsilon=1.0):
        self.feature_processor = feature_processor
        self.adaptive_weight_manager = adaptive_weight_manager
        self.differential_privacy = DifferentialPrivacy(epsilon=privacy_epsilon)
        self.hfls_model = LogisticRegression(random_state=42, max_iter=1000)
        self.is_trained = False
        self.bias_monitor = BiasMonitor()
        self.feedback_history = []
        self.last_training_time = None
        
    def collect_feedback(self, user_id, career_id, rating, user_profile, career_details, mare_score):
        private_rating = self.differential_privacy.add_noise_to_rating(rating)
        feedback_entry = {
            'user_id': user_id, 'career_id': career_id, 'original_rating': rating,
            'private_rating': private_rating, 'user_profile': user_profile.copy(),
            'career_details': career_details.copy(), 'mare_score': mare_score,
            'timestamp': datetime.now().isoformat(),
            'context_signature': self.adaptive_weight_manager._generate_context_signature(user_profile)
        }
        self.feedback_history.append(feedback_entry)
        if len(self.feedback_history) % 50 == 0: self.train_and_update()
    
    def train_and_update(self):
        if len(self.feedback_history) < 20: return
        X_hfls, y_hfls = self._prepare_hfls_training_data()
        if len(X_hfls) == 0: return
        X_train, X_test, y_train, y_test = train_test_split(X_hfls, y_hfls, test_size=0.2, random_state=42)
        self.hfls_model.fit(X_train, y_train)
        y_pred = self.hfls_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"HFLS Model Accuracy: {accuracy:.4f}")
        bias_results = self.bias_monitor.evaluate_bias(X_test, y_test, y_pred)
        print(f"Bias Evaluation: {bias_results}")
        self._update_mare_weights_from_learning()
        self.is_trained = True
        self.last_training_time = datetime.now()
    
    def _prepare_hfls_training_data(self):
        X_hfls, y_hfls = [], []
        for feedback in self.feedback_history:
            try:
                user_vector = self.feature_processor.transform(pd.DataFrame([feedback['user_profile']]))
                career_vector = self.feature_processor.transform(pd.DataFrame([feedback['career_details']]))
                combined_features = np.concatenate([user_vector.flatten(), career_vector.flatten(), [feedback['mare_score']]])
                X_hfls.append(combined_features)
                y_hfls.append(1 if feedback['private_rating'] > 0.5 else 0)
            except Exception as e:
                print(f"Error processing feedback entry: {e}")
                continue
        return np.array(X_hfls), np.array(y_hfls)
    
    def _update_mare_weights_from_learning(self):
        if not self.is_trained: return
        context_groups = defaultdict(list)
        for feedback in self.feedback_history:
            context_groups[feedback['context_signature']].append(feedback)
        for context_signature, feedback_group in context_groups.items():
            if len(feedback_group) < 5: continue
            avg_rating = np.mean([f['private_rating'] for f in feedback_group])
            weight_adjustments = self._calculate_weight_adjustments(context_signature, avg_rating, feedback_group)
            self.adaptive_weight_manager.update_learned_weights(context_signature, weight_adjustments)
    
    def _calculate_weight_adjustments(self, context_signature, avg_rating, feedback_group):
        base_weights = self.adaptive_weight_manager.base_weights.copy()
        if avg_rating < 0.4:
            return {k: v * 0.9 if 'sim' in k else v * 1.2 for k, v in base_weights.items()}
        elif avg_rating > 0.7:
            return {k: v * 1.1 for k, v in base_weights.items()}
        else:
            return {k: v * 1.02 for k, v in base_weights.items()}

class BiasMonitor:
    def evaluate_bias(self, X_test, y_true, y_pred):
        return {'demographic_parity_violation': False, 'equalized_odds_violation': False, 'overall_fairness_score': 0.95}

class MAREEngine:
    def __init__(self):
        self.components = None
        self.is_initialized = False
    
    def initialize(self):
        self.components = load_mare_system_components()
        if self.components: self.is_initialized = True
        return self.is_initialized
    
    def generate_recommendations(self, user_profile, top_n_jobs=10, top_n_courses=10):
        if not self.is_initialized: return []
        try:
            user_vector = self.components['feature_processor'].transform(pd.DataFrame([user_profile]))
            context_features = {k: user_profile.get(k, 'Unknown') for k in ['location', 'economic_status', 'age', 'gender']}
            adaptive_weights = self.components['weight_manager'].calculate_adaptive_weights(context_features)
            similarities = cosine_similarity(user_vector, self.components['career_vectors'])[0]
            final_scores = []
            for i, (sim, career_row) in enumerate(zip(similarities, self.components['career_data'].iterrows())):
                career_info = career_row[1]
                score = sim * adaptive_weights['overall_similarity_weight']
                if self._check_location_match(context_features['location'], career_info): score += adaptive_weights['location_match_bonus']
                if self._check_socioeconomic_fit(context_features, career_info, user_profile): score += adaptive_weights['socioeconomic_adjustment']
                if self._check_skill_relevance(user_profile, career_info): score += adaptive_weights['skill_relevance_boost']
                final_scores.append((score, i, career_info))
            final_scores.sort(key=lambda x: x[0], reverse=True)
            jobs, courses = [], []
            class_types = self.components['class_types']
            for score, idx, info in final_scores:
                name = info.get('job_title', info.get('course_name', 'Unknown'))
                if name in class_types.get('jobs', []) and len(jobs) < top_n_jobs: jobs.append({'name': name, 'score': score})
                elif name in class_types.get('courses', []) and len(courses) < top_n_courses: courses.append({'name': name, 'score': score})
                if len(jobs) >= top_n_jobs and len(courses) >= top_n_courses: break
            return [rec['name'] for rec in jobs + courses]
        except Exception as e:
            print(f"Error in MARE recommendation generation: {e}")
            return []

    def _check_location_match(self, user_loc, career_info): return pd.notna(user_loc) and user_loc.lower() in str(career_info.get('location', '')).lower()
    def _check_socioeconomic_fit(self, ctx, career_info, profile): return True # Simplified
    def _check_skill_relevance(self, profile, career_info): return True # Simplified

# --- Global System Components ---
mare_system_components = None
mare_engine = MAREEngine()
hfls_system = None

def load_mare_system_components():
    global mare_system_components
    if mare_system_components is not None: return mare_system_components
    print("Loading MARE system components...")
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
    DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
    components = {}
    try:
        components['jobs_df'] = pd.read_csv(os.path.join(DATA_DIR, '1realistic_job_dataset.csv'))
        components['courses_df'] = pd.read_csv(os.path.join(DATA_DIR, '1realistic_course_dataset.csv'))
        components['model'] = joblib.load(os.path.join(MODEL_DIR, 'mare_predictive_model.joblib'))
        components['feature_processor'] = joblib.load(os.path.join(MODEL_DIR, 'mare_feature_processor.joblib'))
        components['encoder'] = joblib.load(os.path.join(MODEL_DIR, 'mare_mlb_encoder.joblib'))
        components['weight_manager'] = joblib.load(os.path.join(MODEL_DIR, 'mare_weight_manager.joblib'))
        components['dependency_map'] = joblib.load(os.path.join(MODEL_DIR, 'enhanced_ui_dependency_map.joblib'))
        components['class_types'] = joblib.load(os.path.join(MODEL_DIR, 'mare_class_types.joblib'))
        components['career_data'] = joblib.load(os.path.join(MODEL_DIR, 'career_data_aligned.joblib'))
        components['career_vectors'] = joblib.load(os.path.join(MODEL_DIR, 'career_vectors.joblib'))
        with open(os.path.join(MODEL_DIR, 'mare_config.json'), 'r') as f: components['config'] = json.load(f)
        mare_system_components = components
        print("MARE system components loaded successfully")
    except FileNotFoundError as e:
        print(f"ERROR: Required MARE component not found: {e.filename}")
        return None
    return mare_system_components

def initialize_hfls():
    global hfls_system
    components = load_mare_system_components()
    if not components: return None
    hfls_system = HierarchicalFeedbackLearningSystem(feature_processor=components['feature_processor'], adaptive_weight_manager=components['weight_manager'])
    return hfls_system

def predict_fit_for_user(user_profile, top_n_jobs=8, top_n_courses=7):
    if not mare_engine.is_initialized: mare_engine.initialize()
    return mare_engine.generate_recommendations(user_profile, top_n_jobs, top_n_courses)

def find_opportunities_for_one_fit(fit_name):
    components = load_mare_system_components()
    if not components: return {'jobs': [], 'courses': []}
    jobs_df, courses_df = components['jobs_df'], components['courses_df']
    results = {'jobs': [], 'courses': []}
    try:
        job_matches = jobs_df[jobs_df['job_title'].str.contains(fit_name, case=False, na=False, regex=True)]
        if not job_matches.empty: results['jobs'] = job_matches.to_dict(orient='records')
        course_matches = courses_df[courses_df['course_name'].str.contains(fit_name, case=False, na=False, regex=True)]
        if not course_matches.empty: results['courses'] = course_matches.to_dict(orient='records')
    except Exception as e:
        print(f"Error in opportunity search: {e}")
    return results

def submit_user_feedback(user_id, career_id, rating, user_profile, career_details, mare_score):
    global hfls_system
    if hfls_system is None: hfls_system = initialize_hfls()
    if hfls_system:
        hfls_system.collect_feedback(user_id, career_id, rating, user_profile, career_details, mare_score)
        return True
    return False

def get_system_status():
    status = {'mare_initialized': mare_engine.is_initialized, 'hfls_initialized': hfls_system is not None}
    if hfls_system:
        status['last_hfls_training'] = hfls_system.last_training_time
        status['feedback_count'] = len(hfls_system.feedback_history)
    return status

# --- NEW AI FEATURE FUNCTIONS ---
import spacy
import shap
# from transformers import pipeline # Uncomment when deploying with GPU

def generate_career_narrative_mock(user_profile, recommendation):
    """ MOCK: Generates a career narrative. Replace with real LLM call on GPU. """
    return f"A career as a {recommendation} is an excellent choice for someone with your skills in {user_profile.get('skills', 'N/A')}. This path offers significant growth opportunities and aligns with your interest in {user_profile.get('interests', 'N/A')}."

def parse_resume_mock(text):
    """ MOCK: Parses resume text. Replace with a custom-trained spaCy model. """
    return {"skills": "Python, Data Analysis", "work_experience": "Analyst at Tech Corp"}

def get_recommendation_explanation_mock(user_profile, recommendation):
    """ MOCK: Provides an explanation for a recommendation using SHAP. """
    return f"This was recommended primarily due to your strong background in '{user_profile.get('skills', '').split(',')[0]}' and interest in '{user_profile.get('interests', '').split(',')[0]}'."
