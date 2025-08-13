# ==============================================================================
# File: app/models.py
# Description: Defines the database schema for Users and their detailed Profiles
#              using Flask-SQLAlchemy. This structure holds all user account
#              information and the rich profile data needed for AI recommendations.
# ==============================================================================
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()

class User(UserMixin, db.Model):
    """User account model for authentication."""
    __tablename__ = 'user'
    
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(150), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    user_type = db.Column(db.String(50), nullable=False)  # 'student' or 'professional'

    profile = db.relationship('Profile', backref='user', uselist=False, cascade="all, delete-orphan")

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Profile(db.Model):
    """Stores the detailed user profile for AI recommendations."""
    __tablename__ = 'profile'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, unique=True)

    # --- Profile Fields ---
    age = db.Column(db.String(10))
    gender = db.Column(db.String(50))
    location = db.Column(db.String(100))
    economic_status = db.Column(db.String(100))
    educational_detail = db.Column(db.Text)
    major_subjects = db.Column(db.Text)
    skills = db.Column(db.Text)
    interests = db.Column(db.Text)
    languages = db.Column(db.Text)
    other_courses = db.Column(db.Text)
    personality_description = db.Column(db.Text)
    work_experience = db.Column(db.Text, nullable=True) # For resume parsing

    # --- System Generated Fields ---
    recommendations = db.Column(db.Text, nullable=True) # Comma-separated list
    feedback_history = db.Column(db.Text, nullable=True, default='[]') # Stores JSON of user feedback

    def to_dict(self):
        """Converts the Profile object into a dictionary for the AI model."""
        return {c.name: getattr(self, c.name) for c in self.__table__.columns if c.name not in ['id', 'user_id', 'feedback_history', 'recommendations']}
