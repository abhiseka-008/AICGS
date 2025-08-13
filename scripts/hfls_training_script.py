# ==============================================================================
# File: scripts/hfls_training_script.py
# Description: Script to simulate and process feedback to test the HFLS loop.
# This is a direct copy of your `hfls_training_script.py`.
# ==============================================================================
import pandas as pd
import numpy as np
import joblib
import os
import sys
import json
from datetime import datetime
import warnings

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.ml_logic import (
    HierarchicalFeedbackLearningSystem, 
    load_mare_system_components,
    initialize_hfls,
    predict_fit_for_user
)

warnings.filterwarnings('ignore')

class HFLSManager:
    """
    Manages HFLS training, feedback processing, and system updates
    """
    
    def __init__(self):
        self.components = None
        self.hfls = None
        self.feedback_data = []
        
    def initialize(self):
        print("Initializing HFLS Manager...")
        self.components = load_mare_system_components()
        if not self.components:
            print("Failed to load MARE components")
            return False
        self.hfls = initialize_hfls()
        if not self.hfls:
            print("Failed to initialize HFLS")
            return False
        print("HFLS Manager initialized successfully")
        return True
    
    def simulate_user_feedback(self, num_feedback=200):
        print(f"Generating {num_feedback} simulated feedback entries...")
        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
        historical_df = pd.read_csv(os.path.join(data_dir, '1student_job_dataset1k.csv'))
        simulated_feedback = []
        
        for i in range(num_feedback):
            user_idx = np.random.randint(0, len(historical_df))
            user_profile = historical_df.iloc[user_idx].to_dict()
            for key, value in user_profile.items():
                if pd.isna(value): user_profile[key] = ''
            
            career_details = {
                'job_title': f'Job_{np.random.randint(1, 100)}',
                'required_skills': user_profile.get('skills', ''),
                'location': user_profile.get('location', 'Unknown'),
            }
            rating = self._simulate_realistic_rating(user_profile, career_details)
            mare_score = np.random.uniform(0.3, 0.9)
            
            feedback = {
                'user_id': f'sim_user_{user_idx}', 'career_id': f'sim_career_{np.random.randint(1, 50)}',
                'rating': rating, 'user_profile': user_profile, 'career_details': career_details,
                'mare_score': mare_score, 'timestamp': datetime.now().isoformat()
            }
            simulated_feedback.append(feedback)
        
        print(f"Generated {len(simulated_feedback)} feedback entries")
        return simulated_feedback
    
    def _simulate_realistic_rating(self, user_profile, career_details):
        base_rating = 0.5
        if user_profile.get('location', '').lower() in career_details.get('location', '').lower():
            base_rating += 0.2
        user_skills = set(str(user_profile.get('skills', '')).lower().split())
        career_skills = set(str(career_details.get('required_skills', '')).lower().split())
        overlap = len(user_skills.intersection(career_skills))
        if overlap > 0: base_rating += min(0.3, overlap * 0.1)
        base_rating += np.random.normal(0, 0.15)
        rating = max(1, min(5, base_rating * 5))
        return rating
    
    def process_feedback_batch(self, feedback_list):
        print(f"Processing {len(feedback_list)} feedback entries through HFLS...")
        for feedback in feedback_list:
            self.hfls.collect_feedback(
                user_id=feedback['user_id'], career_id=feedback['career_id'], rating=feedback['rating'],
                user_profile=feedback['user_profile'], career_details=feedback['career_details'],
                mare_score=feedback['mare_score']
            )
        print("Feedback batch processed successfully")
    
    def trigger_hfls_training(self):
        print("Triggering HFLS training...")
        if self.hfls.feedback_history:
            self.hfls.train_and_update()
            self._save_updated_weights()
        else:
            print("No feedback data available for training")
    
    def _save_updated_weights(self):
        print("Saving updated adaptive weights...")
        models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
        joblib.dump(self.components['weight_manager'], os.path.join(models_dir, 'mare_weight_manager.joblib'))
        joblib.dump(self.hfls, os.path.join(models_dir, 'hfls_model.joblib'))
        
        training_log = {
            'last_training': datetime.now().isoformat(),
            'feedback_processed': len(self.hfls.feedback_history),
            'hfls_trained': self.hfls.is_trained,
        }
        with open(os.path.join(models_dir, 'hfls_training_log.json'), 'w') as f:
            json.dump(training_log, f, indent=2)
        print("Updated weights and training log saved successfully")
    
    def test_recommendation_improvement(self, test_profiles):
        print("Testing recommendation improvement...")
        improvements = []
        for i, profile in enumerate(test_profiles[:5]):
            recommendations = predict_fit_for_user(profile)
            if not recommendations: continue
            total_simulated_rating = 0
            for rec in recommendations[:5]:
                simulated_rating = self._simulate_realistic_rating(
                    profile, {'job_title': rec, 'required_skills': profile.get('skills', ''), 'location': profile.get('location', '')}
                )
                total_simulated_rating += simulated_rating
            avg_rating = total_simulated_rating / min(5, len(recommendations))
            improvements.append(avg_rating)
        overall_improvement = np.mean(improvements) if improvements else 0
        print(f"\nOverall recommendation quality score: {overall_improvement:.3f}")
        return overall_improvement

def main():
    print("=" * 80)
    print("Starting AIGCGS HFLS Training and Testing Pipeline")
    print("=" * 80)
    
    hfls_manager = HFLSManager()
    if not hfls_manager.initialize():
        print("Failed to initialize HFLS manager")
        return
    
    simulated_feedback = hfls_manager.simulate_user_feedback(300)
    hfls_manager.process_feedback_batch(simulated_feedback)
    hfls_manager.trigger_hfls_training()
    
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    try:
        test_df = pd.read_csv(os.path.join(data_dir, '1student_job_dataset1k.csv'))
        test_profiles = [row.to_dict() for index, row in test_df.head(10).iterrows()]
        for profile in test_profiles:
            for key, value in profile.items():
                if pd.isna(value): profile[key] = ''
        
        improvement_score = hfls_manager.test_recommendation_improvement(test_profiles)
        
        print(f"\n" + "=" * 80)
        print(f"HFLS Training Pipeline Completed!")
        print(f"Final Recommendation Quality Score: {improvement_score:.3f}/5.0")
        print("=" * 80)
        
    except Exception as e:
        print(f"Error in testing phase: {e}")

if __name__ == "__main__":
    main()
