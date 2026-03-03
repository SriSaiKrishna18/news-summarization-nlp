from setuptools import setup, find_packages

setup(
    name="news-summarization",
    version="1.0.0",
    description="State-of-the-Art News Summarization System using T5 Transformers",
    author="Sri Sai Krishna",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "transformers>=4.40.0",
        "torch>=2.1.0",
        "datasets>=2.18.0",
        "accelerate>=0.29.0",
        "peft>=0.10.0",
        "rouge-score>=0.1.2",
        "bert-score>=0.3.13",
        "newspaper3k>=0.2.8",
        "feedparser>=6.0.0",
        "sumy>=0.11.0",
        "fastapi>=0.110.0",
        "uvicorn>=0.29.0",
        "streamlit>=1.34.0",
        "pandas>=2.2.0",
        "pyyaml>=6.0.0",
    ],
    extras_require={
        "dev": ["pytest", "black", "flake8"],
    },
)
