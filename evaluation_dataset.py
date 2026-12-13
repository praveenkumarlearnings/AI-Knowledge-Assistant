
EVALUATION_DATASET = [
    {
        "question": "What is the candidate's current job title?",
        "expected_answer": "Associate Software Engineer",
        "relevant_sources": ["pwc.pdf"],
        "relevant_chunk_ids": ["a4cde9f44958733d_1"],
    },
    {
        "question": "Which company does the candidate currently work for?",
        "expected_answer": "Techzit Info Dynamics Pvt. Ltd.",
        "relevant_sources": ["pwc.pdf"],
        "relevant_chunk_ids": ["a4cde9f44958733d_1"],
    },
    {
        "question": "When did the candidate start the current job?",
        "expected_answer": "March 2025",
        "relevant_sources": ["pwc.pdf"],
        "relevant_chunk_ids": ["a4cde9f44958733d_1"],
    },
    {
        "question": "What are the main responsibilities of the PwC Specialist Risk Consulting role?",
        "expected_answer": "Enterprise and operational risk management, internal controls, compliance, process reviews and financial risk.",
        "relevant_sources": ["PwC_Specialist_RC_Job_Description.pdf"],
        "relevant_chunk_ids": ["b6a274feff8b0288_2"],
    },
    {
        "question": "What technical skills are preferred for the PwC role?",
        "expected_answer": "Python, SQL and foundational AI, ML and GenAI knowledge.",
        "relevant_sources": ["PwC_Specialist_RC_Job_Description.pdf"],
        "relevant_chunk_ids": ["b6a274feff8b0288_3"],
    },
    {
        "question": "What skills are common between the candidate's resume and the PwC job description?",
        "expected_answer": "Python, SQL, AI/ML knowledge, analytical thinking and problem-solving.",
        "relevant_sources": [
            "pwc.pdf",
            "PwC_Specialist_RC_Job_Description.pdf",
        ],
        "relevant_chunk_ids": [
            "a4cde9f44958733d_3",
            "b6a274feff8b0288_3",
        ],
    },
]
