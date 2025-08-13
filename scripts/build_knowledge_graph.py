# ==============================================================================
# File: scripts/build_knowledge_graph.py
# Description: Script to populate a Neo4j database from your CSV files.
#              This creates a network of skills, jobs, and courses to enable
#              advanced, multi-step recommendation queries.
# ==============================================================================
from neo4j import GraphDatabase
import pandas as pd
import os

class KnowledgeGraphBuilder:
    def __init__(self, uri, user, password):
        try:
            self.driver = GraphDatabase.driver(uri, auth=(user, password))
            self.driver.verify_connectivity()
            print("Successfully connected to Neo4j.")
        except Exception as e:
            print(f"Failed to connect to Neo4j: {e}")
            self.driver = None

    def close(self):
        if self.driver is not None:
            self.driver.close()

    def run_query(self, query, parameters=None):
        if self.driver is None: return
        with self.driver.session() as session:
            result = session.run(query, parameters)
            return [record for record in result]

    def create_constraints(self):
        """Create uniqueness constraints for faster merging and data integrity."""
        print("Creating database constraints...")
        queries = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Skill) REQUIRE s.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (j:Job) REQUIRE j.title IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Course) REQUIRE c.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (co:Company) REQUIRE co.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (i:Institution) REQUIRE i.name IS UNIQUE",
        ]
        for query in queries:
            self.run_query(query)
        print("Constraints created successfully.")

    def load_skills(self, df, skill_col='required_skills'):
        print(f"Loading skills from column '{skill_col}'...")
        with self.driver.session() as session:
            all_skills = set()
            for s in df[skill_col].dropna():
                for skill in s.split(','):
                    skill_name = skill.strip()
                    if skill_name:
                        all_skills.add(skill_name)
            
            # Use UNWIND for efficient bulk creation
            session.run("""
                UNWIND $skills as skill_name
                MERGE (s:Skill {name: skill_name})
            """, skills=list(all_skills))
        print(f"Loaded {len(all_skills)} unique skills.")

    def load_jobs_and_companies(self, df):
        print("Loading jobs, companies, and their relationships...")
        with self.driver.session() as session:
            for index, row in df.iterrows():
                if pd.isna(row['job_title']) or pd.isna(row['company']):
                    continue
                
                # Create Job and Company nodes, and the relationship between them
                session.run("""
                    MERGE (co:Company {name: $company_name})
                    MERGE (j:Job {title: $job_title})
                    MERGE (j)-[:OFFERED_BY]->(co)
                """, company_name=row['company'], job_title=row['job_title'])
                
                # Create relationships from Job to Skills
                if pd.notna(row['required_skills']):
                    for skill_name in row['required_skills'].split(','):
                        skill_name = skill_name.strip()
                        if skill_name:
                            session.run("""
                                MATCH (j:Job {title: $job_title})
                                MATCH (s:Skill {name: $skill_name})
                                MERGE (j)-[:REQUIRES_SKILL]->(s)
                            """, job_title=row['job_title'], skill_name=skill_name)
    
    def load_courses_and_institutions(self, df):
        print("Loading courses, institutions, and their relationships...")
        with self.driver.session() as session:
            for index, row in df.iterrows():
                if pd.isna(row['course_name']) or pd.isna(row['institution']):
                    continue
                
                session.run("""
                    MERGE (i:Institution {name: $inst_name})
                    MERGE (c:Course {name: $course_name})
                    MERGE (c)-[:OFFERED_BY]->(i)
                """, inst_name=row['institution'], course_name=row['course_name'])
                
                if pd.notna(row['skills']):
                    for skill_name in row['skills'].split(','):
                        skill_name = skill_name.strip()
                        if skill_name:
                            session.run("""
                                MATCH (c:Course {name: $course_name})
                                MATCH (s:Skill {name: $skill_name})
                                MERGE (c)-[:TEACHES_SKILL]->(s)
                            """, course_name=row['course_name'], skill_name=skill_name)

def main():
    """Main function to build the knowledge graph."""
    print("=" * 80)
    print("Starting AIGCGS Knowledge Graph Build Pipeline")
    print("=" * 80)

    # --- IMPORTANT: Update with your Neo4j credentials ---
    # You can get these when you start a new Neo4j Desktop database.
    NEO4J_URI = "bolt://localhost:7687"
    NEO4J_USER = "neo4j"
    NEO4J_PASSWORD = "password" # Use the password you set for your database

    builder = KnowledgeGraphBuilder(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    if builder.driver is None:
        print("\nCould not connect to Neo4j. Please ensure the database is running and credentials are correct.")
        print("=" * 80)
        return

    # Define paths
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    jobs_df = pd.read_csv(os.path.join(data_dir, '1realistic_job_dataset.csv'))
    courses_df = pd.read_csv(os.path.join(data_dir, '1realistic_course_dataset.csv'))
    
    print("Clearing existing graph data...")
    builder.run_query("MATCH (n) DETACH DELETE n")

    # Create constraints for performance and data integrity
    builder.create_constraints()

    # Load data
    builder.load_skills(jobs_df, 'required_skills')
    builder.load_skills(courses_df, 'skills')
    builder.load_jobs_and_companies(jobs_df)
    builder.load_courses_and_institutions(courses_df)

    print("\nKnowledge Graph build complete!")
    print("You can now explore the graph in the Neo4j Browser.")
    print("=" * 80)
    builder.close()

if __name__ == "__main__":
    # This script requires a running Neo4j instance.
    # To run, start your Neo4j database, update the credentials above,
    # and then execute this script.
    main()
