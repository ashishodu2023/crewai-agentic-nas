from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="crewai-nas",
    version="0.1.0",
    author="CrewAI NAS Team", 
    author_email="contact@example.com",
    description="CrewAI Neural Architecture Search Framework",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/example/crewai-nas",
    packages=find_packages(where="."),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research", 
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0", 
        "crewai>=0.28.0",
        "numpy>=1.21.0",
        "pillow>=8.3.0",
        "matplotlib>=3.5.0",
        "pydantic>=2.0.0",
        "python-dotenv>=0.19.0",
        "scikit-learn>=1.1.0",
        "tqdm>=4.64.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0", 
            "mypy>=0.950",
        ],
        "tracking": [
            "wandb>=0.15.0",
            "tensorboard>=2.10.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "crewai-nas=crewai_nas.main:main",
        ],
    },
)