AI-Powered Global Career Guidance System (AIGCGS)
AIGCGS is a next-generation career co-pilot designed to provide intelligent, adaptive, and ethical guidance to students and professionals worldwide. It goes beyond standard recommendation systems by using a multi-layered AI approach to deliver personalized, explainable, and actionable career insights.

This repository contains the full source code for the AIGCGS platform, including the web application, the core machine learning engine, and all advanced AI feature modules.

✨ Core Features in Detail
1. Adaptive Recommendations (MARE)
What it is: The Multi-Dimensional Adaptive Recommendation Engine (MARE) is the core prediction system. Instead of a one-size-fits-all approach, it dynamically adjusts its recommendation logic based on the user's specific context.

How it works: When a user requests recommendations, MARE calculates a final "fit score" for each potential career. This score is a blend of a base prediction and several context-aware bonuses. The AdaptiveWeightManager class analyzes the user's profile (e.g., location: 'Rural', age: 'young') and applies a unique set of weighting rules. For a rural user, the importance of location_match_bonus might be increased, while for a young user, the skill_relevance_boost is prioritized.

Models/Libraries Used:

XGBoost: A powerful gradient boosting model is used to make the initial "fit" prediction based on historical data.

Sentence-Transformers: Used to convert all text data (skills, interests, job descriptions) into meaningful numerical vectors (embeddings), allowing the system to understand semantic similarity.

2. Continuous Learning (HFLS)
What it is: The Hierarchical Feedback Learning System (HLS) is the "conscience" of the platform. It allows the AI to learn from its successes and failures and improve over time, ensuring the recommendations become more relevant with more user interaction.

How it works: When a user rates a recommendation (e.g., 4 out of 5 stars), the feedback is sent to HFLS. First, the DifferentialPrivacy class adds a small amount of random "noise" to the rating, making it impossible to trace back to the specific user while preserving the overall trend. After collecting a batch of feedback (e.g., 50 ratings), HFLS trains an internal LogisticRegression model to understand what factors are leading to good or bad recommendations for different user groups. It then uses these insights to automatically update the rules in MARE's AdaptiveWeightManager.

Models/Libraries Used:

Scikit-learn: Specifically, the LogisticRegression model is used for the supervised learning part of the feedback loop.

NumPy: Used for the mathematical operations involved in applying differential privacy.

3. Resume Parsing
What it is: An automated onboarding feature that allows users to pre-fill their profile by simply uploading their resume or CV.

How it works: When a user uploads a document, the backend extracts the raw text. This text is then processed by a custom-trained Named Entity Recognition (NER) model. The NER model has been taught to identify and extract specific pieces of information like "SKILL," "JOB_TITLE," "COMPANY," and "DEGREE." The extracted information is then structured into a JSON object and sent back to the frontend to automatically populate the fields in the user's profile form.

Models/Libraries Used:

spaCy: A production-grade NLP library used to build, train, and run the custom NER model.

4. Explainable AI (XAI)
What it is: A feature designed to build user trust by making the AI's decision-making process transparent. For each recommendation, it provides a simple, human-readable explanation.

How it works: After the core XGBoost model in MARE makes a prediction, the system uses a SHAP Explainer. SHAP (SHapley Additive exPlanations) is a powerful technique that analyzes the model's output for a specific user and calculates the exact contribution of each of their profile features to the final decision. The system then takes the top contributing features and formats them into a sentence, like: "This was recommended primarily due to your skills in 'Python' and interest in 'Artificial Intelligence'."

Models/Libraries Used:

SHAP: The core library used to compute the feature attributions and generate the explanations.

5. Generative Career Narratives
What it is: An advanced feature that provides users with a personalized, AI-generated story for their top career recommendations, offering deeper insight and guidance.

How it works: For a top recommendation like "Data Scientist," the system uses prompt engineering. It creates a detailed text prompt that includes the user's key skills and interests, the recommended career, and a specific instruction for the AI (e.g., "Act as a helpful career counselor and write an encouraging two-paragraph narrative..."). This prompt is then sent to a locally-run Large Language Model (LLM), which generates the human-like text that is displayed to the user.

Models/Libraries Used:

transformers: The Hugging Face library used to download and run open-source LLMs.

Open-Source LLMs: The system is designed to use models like Llama 3 or Mistral, which are run independently on the system's own hardware.

6. Knowledge Graph Insights
What it is: A sophisticated recommendation enhancement that uncovers "hidden gem" career paths that might be missed by the primary model.

How it works: All skills, job titles, courses, and companies are loaded into a graph database as nodes. The relationships between them (e.g., -[REQUIRES_SKILL]->, -[TEACHES_SKILL]->) are created as edges. The system can then run complex queries to find non-obvious connections. For example, it could find a job that doesn't directly match the user's skills but is highly recommended for people who have taken courses that teach skills similar to the user's.

Models/Libraries Used:

Neo4j: The graph database used to store and query the network of career data.

neo4j (Python driver): The library used by the Python backend to communicate with the Neo4j database.

7. Ethical by Design
What it is: A foundational principle of the system, implemented through proactive bias detection and mitigation.

How it works: During the training of the core MARE model (scripts/train_model.py), the system uses the Fairlearn toolkit. The developer defines which user attributes are "sensitive" (e.g., gender, economic_status) and a fairness metric (e.g., ensuring that the rate of positive recommendations is roughly equal across all groups). The Fairlearn library then helps train a model that is optimized for both accuracy and fairness, reducing the risk of perpetuating societal biases.

Models/Libraries Used:

Fairlearn: The Microsoft library used for algorithmic fairness assessment and mitigation.

🚀 System Architecture
AIGCGS is built on a modular and scalable architecture:

Frontend: A responsive web interface built with Flask, using polished HTML templates, CSS, and interactive JavaScript.

Backend: A robust Flask application that serves the API and manages business logic.

Database: A SQLAlchemy database (SQLite for development) to manage user and profile data.

Core AI Engine (MARE & HFLS): The primary recommendation and learning systems built with XGBoost and Scikit-learn.

Advanced AI Modules:

NLP: spaCy for resume parsing, Sentence-Transformers for semantic understanding.

Generative AI: transformers library for running local LLMs (e.g., Llama 3, Mistral).

Graph AI: Neo4j for knowledge graph storage and querying.

Ethical AI: Fairlearn for bias mitigation and SHAP for explainability.

🔧 Setup and Installation
This project is designed to be run in a containerized environment like GitHub Codespaces or Docker.

Clone the Repository:

git clone <your-repository-url>
cd AIGCGS_Project

Install Dependencies: All required packages are listed in requirements.txt.

pip install -r requirements.txt
# Download the required spaCy model
python -m spacy download en_core_web_sm

Train the AI Models: Before running the application, you must train the core AI models.

python scripts/train_model.py

Run the Web Application:

python app/main.py

The application will be available at http://127.0.0.1:5000.

🔮 Future Roadmap and Potential Enhancements
AIGCGS is a foundational platform with significant potential for growth. The following features are planned for future updates to make the system even more functional and impactful:

1. Enhanced Personalization and Predictive Analytics
Multi-Objective Optimization: Allow users to define their career priorities (e.g., 60% Work-Life Balance, 30% Salary, 10% Remote Work) using interactive sliders. The AI will then find optimal recommendations that satisfy this unique blend of objectives.

Predictive Success Modeling: Go beyond predicting a good "fit" to forecasting a user's potential satisfaction and success trajectory in a recommended role over 1, 3, and 5 years, offering invaluable foresight.

2. AI-Powered Mentorship and Coaching
Proactive AI Mentor: Evolve the generative AI from a reactive chatbot into a proactive coach. The AI could send users personalized notifications, such as "A new course on 'Advanced Kubernetes' has become available that perfectly matches your goal of becoming a DevOps Engineer," or "The demand for your 'Python' skill has increased by 15% in your region."

Mock Interview Simulator: Integrate a feature where users can practice interviewing for their recommended jobs. The AI would ask relevant questions, and a speech-to-text model could analyze their responses for clarity, confidence, and keyword usage.

3. Deeper Labor Market Integration
Real-Time Labor Market Analysis: Build a fully automated data pipeline (scripts/update_datasets.py) that scrapes job boards and educational sites daily. The system could then provide users with real-time insights, such as the top trending skills or the fastest-growing job titles in their city.

Automated Skill-Gap Analysis: When a user expresses interest in a target career, the AI will perform a detailed comparison of their current skills against the real-time requirements for that role, generating a prioritized list of skills to learn.

4. Enterprise and Institutional Features
University Portal: A dedicated dashboard for university career centers to track the career paths of their alumni, understand the skills their students need to develop, and identify curriculum gaps.

Corporate Upskilling: A version for businesses to help their employees identify internal mobility opportunities, find upskilling resources, and plan their career growth within the company.

5. Gamification and User Engagement
Skill Trees and Badges: Introduce gamification elements where users can unlock badges for acquiring new skills or completing courses, and visualize their progress on a personal "skill tree."

Community Features: Allow users to (anonymously) share their career journeys and insights, creating a supportive community of learners and professionals.

Folder Structure
AIGCGS_Project/
├── app/                  # Main Flask application
│   ├── static/           # CSS, JS files
│   ├── templates/        # HTML templates
│   ├── __init__.py
│   ├── main.py           # Flask routes
│   ├── ml_logic.py       # Core AI logic (MARE, HFLS, etc.)
│   └── models.py         # Database schema
├── data/                 # Datasets (.csv)
├── instance/             # Local database file location
├── models/               # Trained AI models (.joblib, etc.)
├── scripts/              # Training and utility scripts
├── .gitignore
├── README.md             # This file
└── requirements.txt      # Python packages
