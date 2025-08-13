# ==============================================================================
# File: app/main.py
# Description: The main Flask application for AIGCGS. It handles all web 
#              requests, user authentication, and orchestrates calls to the 
#              AI logic in ml_logic.py. This version has a unified user flow.
# ==============================================================================
from flask import Flask, request, jsonify, render_template, redirect, url_for, flash
from flask_login import LoginManager, current_user, login_user, logout_user, login_required
from .ml_logic import (
    load_mare_system_components,
    predict_fit_for_user,
    find_opportunities_for_one_fit,
    submit_user_feedback,
    get_system_status,
    mare_engine,
    initialize_hfls,
    generate_career_narrative_mock,
    parse_resume_mock,
    get_recommendation_explanation_mock
)
from .models import db, User, Profile
import os
import json
from datetime import datetime

# --- App Initialization ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'aigcgs-super-secret-key-that-you-should-change'
try:
    os.makedirs(app.instance_path)
except OSError:
    pass
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{os.path.join(app.instance_path, "aigcgs.db")}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# --- Initialize Extensions ---
db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'landing'
login_manager.login_message_category = 'info'
login_manager.login_message = 'Please log in to access AIGCGS.'

# --- AI System Initialization ---
print("Initializing AIGCGS (AI-Powered Global Career Guidance System)...")
components = load_mare_system_components()
if components is None:
    print("CRITICAL ERROR: Could not load MARE components. Run training script first.")
    mare_initialized = False
else:
    print("MARE components loaded successfully.")
    mare_initialized = mare_engine.initialize()

hfls_system = initialize_hfls()
if hfls_system:
    print("HFLS initialized successfully.")
else:
    print("Warning: HFLS initialization failed. Feedback learning disabled.")

# --- User Session Management ---
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

with app.app_context():
    db.create_all()

# --- Authentication and Onboarding Routes (Updated) ---
@app.route('/')
def landing():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    return render_template('landing.html', current_year=datetime.utcnow().year)

@app.route('/auth')
def auth():
    """Directs users to the unified login/signup choice page."""
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    return render_template('auth.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Handles user registration for all users."""
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        if not all([name, email, password]):
            flash('All fields are required.', 'warning')
            return redirect(url_for('signup'))
        if User.query.filter_by(email=email).first():
            flash('Email address is already registered. Please log in.', 'info')
            return redirect(url_for('login'))
        
        # Create a new user with a generic type
        new_user = User(name=name, email=email, user_type='general')
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        
        login_user(new_user)
        flash(f'Welcome to AIGCGS, {name}! Your account has been created.', 'success')
        return redirect(url_for('profile'))
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user)
            flash(f'Welcome back, {user.name}!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid email or password. Please try again.', 'danger')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been successfully logged out.', 'success')
    return redirect(url_for('landing'))

# --- Core Application Routes ---
@app.route('/home')
@login_required
def home():
    user_recommendations = []
    if current_user.profile and current_user.profile.recommendations:
        user_recommendations = current_user.profile.recommendations.split(', ')
    return render_template('dashboard.html', user_recommendations=user_recommendations, class_types=components.get('class_types', {}))

@app.route('/profile')
@login_required
def profile():
    user_profile_dict = current_user.profile.to_dict() if current_user.profile else None
    return render_template('index.html', dependency_map=components.get('dependency_map', {}), user_profile=user_profile_dict, class_types=components.get('class_types', {}))

@app.route('/recommendations')
@login_required
def recommendations_page():
    user_recommendations = []
    if current_user.profile and current_user.profile.recommendations:
        user_recommendations = current_user.profile.recommendations.split(', ')
    return render_template('recommendations.html', recommendations=user_recommendations, class_types=components.get('class_types', {}))

@app.route('/explore')
@login_required
def explore():
    jobs_df = components.get('jobs_df')
    courses_df = components.get('courses_df')
    sample_jobs = jobs_df.sample(10).to_dict(orient='records') if jobs_df is not None and not jobs_df.empty else []
    sample_courses = courses_df.sample(10).to_dict(orient='records') if courses_df is not None and not courses_df.empty else []
    return render_template('explore.html', sample_jobs=sample_jobs, sample_courses=sample_courses)

@app.route('/courses')
@login_required
def courses_page():
    courses_df = components.get('courses_df')
    all_courses = courses_df.to_dict(orient='records') if courses_df is not None else []
    return render_template('courses_page.html', courses=all_courses)

@app.route('/jobs')
@login_required
def jobs_page():
    jobs_df = components.get('jobs_df')
    all_jobs = jobs_df.to_dict(orient='records') if jobs_df is not None else []
    return render_template('jobs_page.html', jobs=all_jobs)

@app.route('/skills')
@login_required
def skills():
    return render_template('skills.html')

@app.route('/about')
@login_required
def about():
    return render_template('about.html')

# --- API Endpoints ---
@app.route('/api/save_and_recommend', methods=['POST'])
@login_required
def save_and_recommend():
    try:
        profile_data = request.json
        profile = current_user.profile or Profile(user_id=current_user.id)
        for key, value in profile_data.items():
            if hasattr(profile, key): setattr(profile, key, value)
        
        recommendations = predict_fit_for_user(profile_data)
        profile.recommendations = ', '.join(recommendations)
        db.session.add(profile)
        db.session.commit()

        narratives = {rec: generate_career_narrative_mock(profile_data, rec) for rec in recommendations}
        explanations = {rec: get_recommendation_explanation_mock(profile_data, rec) for rec in recommendations}

        return jsonify({
            'success': True, 'message': 'Profile saved and recommendations generated!',
            'recommendations': recommendations, 'class_types': components.get('class_types', {}),
            'narratives': narratives, 'explanations': explanations
        })
    except Exception as e:
        db.session.rollback()
        print(f"Error in save_and_recommend: {e}")
        return jsonify({'success': False, 'message': f'An error occurred: {str(e)}'}), 500

@app.route('/api/get_opportunities', methods=['POST'])
@login_required
def get_opportunities():
    try:
        fit_name = request.json.get('fit_name')
        if not fit_name:
            return jsonify({'success': False, 'message': 'Fit name is required.'}), 400
        opportunities = find_opportunities_for_one_fit(fit_name)
        return jsonify({'success': True, 'opportunities': opportunities})
    except Exception as e:
        print(f"Error in get_opportunities: {e}")
        return jsonify({'success': False, 'message': f'An error occurred: {str(e)}'}), 500

@app.route('/api/submit_feedback', methods=['POST'])
@login_required
def feedback_endpoint():
    data = request.json
    success = submit_user_feedback(
        user_id=current_user.id, career_id=data.get('career_name'), rating=data.get('rating'),
        user_profile=current_user.profile.to_dict(), career_details={}, mare_score=0.5
    )
    if success:
        flash('Thank you! Your feedback helps AIGCGS improve.', 'success')
    return jsonify({'success': success})

@app.route('/api/parse_resume', methods=['POST'])
@login_required
def parse_resume_endpoint():
    if 'resume' not in request.files:
        return jsonify({"success": False, "error": "No file part"}), 400
    file = request.files['resume']
    if file.filename == '':
        return jsonify({"success": False, "error": "No selected file"}), 400
    
    file_content = file.read().decode('utf-8', errors='ignore')
    parsed_data = parse_resume_mock(file_content)
    
    return jsonify({"success": True, "data": parsed_data})

# --- Error Handlers ---
@app.errorhandler(404)
def not_found_error(error): return render_template('404.html'), 404
@app.errorhandler(500)
def internal_error(error): db.session.rollback(); return render_template('500.html'), 500

# --- Main Runner ---
if __name__ == '__main__':
    app.run(debug=True, port=5000)
