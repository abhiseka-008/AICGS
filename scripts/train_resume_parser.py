# ==============================================================================
# File: scripts/train_resume_parser.py
# Description: Script to train a custom spaCy NER model for resume parsing.
#              This script is a template; you need to provide annotated
#              training data to create a high-quality model.
# ==============================================================================
import spacy
from spacy.tokens import DocBin
from spacy.cli.train import train
import json
import random

def create_training_data(nlp, data):
    """Converts annotated data into spaCy's binary format."""
    db = DocBin()
    for text, annotations in data:
        doc = nlp.make_doc(text)
        ents = []
        for start, end, label in annotations.get("entities", []):
            span = doc.char_span(start, end, label=label, alignment_mode="contract")
            if span is None:
                print(f"Skipping entity: text '{text[start:end]}' not found in doc.")
            else:
                ents.append(span)
        try:
            doc.ents = ents
            db.add(doc)
        except ValueError as e:
            print(f"Error setting entities for doc: {e}")
    return db

def main():
    """Main training function for the resume parser."""
    print("=" * 80)
    print("Starting AIGCGS Resume Parser Training Pipeline")
    print("=" * 80)

    # --- Step 1: Create or load your annotated training data ---
    # This is the most critical step. You need a good amount of high-quality
    # annotated data. The format is a list of tuples:
    # (text, {"entities": [(start_char, end_char, "LABEL")]})
    # For this example, we'll use a small dummy dataset.
    print("Loading training data...")
    TRAIN_DATA = [
        ("John Doe has skills in Python and Java.", {"entities": [(23, 29, "SKILL"), (34, 38, "SKILL")]}),
        ("Worked as a Software Engineer at Google.", {"entities": [(12, 30, "JOB_TITLE"), (34, 40, "COMPANY")]}),
        ("Graduated with a Bachelor of Science in Computer Science from MIT.", {"entities": [(17, 40, "DEGREE"), (44, 60, "MAJOR"), (66, 69, "UNIVERSITY")]}),
        ("My core competencies include Machine Learning and Data Analysis.", {"entities": [(29, 46, "SKILL"), (51, 65, "SKILL")]})
    ]
    
    # --- Step 2: Setup spaCy ---
    # Load a blank English model. Using a blank model is better for training
    # a new entity recognizer from scratch.
    nlp = spacy.blank("en")
    print("Creating spaCy training and validation files...")
    
    # Split data into training and validation sets
    random.shuffle(TRAIN_DATA)
    split_point = int(len(TRAIN_DATA) * 0.8)
    train_data = TRAIN_DATA[:split_point]
    dev_data = TRAIN_DATA[split_point:]

    # Create DocBin objects
    train_db = create_training_data(nlp, train_data)
    dev_db = create_training_data(nlp, dev_data)
    
    # Save to disk
    train_db.to_disk("./train.spacy")
    dev_db.to_disk("./dev.spacy")
    print("Training and validation data created successfully.")

    # --- Step 3: Create a training config file ---
    # This would typically be a separate .cfg file, but we create it here for simplicity.
    # This config is a basic starting point.
    config_str = """
    [paths]
    train = "./train.spacy"
    dev = "./dev.spacy"
    vectors = null
    
    [system]
    gpu_allocator = "pytorch"

    [nlp]
    lang = "en"
    pipeline = ["tok2vec", "ner"]
    batch_size = 1000

    [components]

    [components.tok2vec]
    factory = "tok2vec"

    [components.ner]
    factory = "ner"
    
    [corpora]
    
    [corpora.train]
    @readers = "spacy.Corpus.v1"
    path = ${paths.train}
    
    [corpora.dev]
    @readers = "spacy.Corpus.v1"
    path = ${paths.dev}
    
    [training]
    patience = 1600
    max_epochs = 100
    
    [training.optimizer]
    @optimizers = "Adam.v1"
    """
    with open("config.cfg", "w") as f:
        f.write(config_str)
    print("Training config file 'config.cfg' created.")

    # --- Step 4: Train the model ---
    print("\nStarting model training...")
    print("NOTE: This is a mock training run. To perform real training, you would uncomment the 'train' command.")
    # In a real scenario, you would run:
    # from spacy.cli.train import train
    # train("config.cfg", "models/resume_parser", overrides={"training.max_epochs": 10})
    print("\nMock training complete. A real training process would be initiated here.")
    print("The trained model would be saved in the 'models/resume_parser' directory.")
    print("You would then load this model in `app/ml_logic.py` for live parsing.")
    print("=" * 80)

if __name__ == "__main__":
    main()
