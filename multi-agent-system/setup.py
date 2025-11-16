"""
Setup script for the Multi-Agent System.
"""
from setuptools import setup, find_packages
from pathlib import Path

# Read README file
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

# Read requirements
requirements_file = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_file.exists():
    requirements = requirements_file.read_text().strip().split('\n')
    requirements = [req.strip() for req in requirements if req.strip() and not req.startswith('#')]

setup(
    name="multi-agent-system",
    version="1.0.0",
    description="A comprehensive multi-agent system with advanced coordination and communication capabilities",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Multi-Agent System Team",
    author_email="team@multiagentsystem.com",
    url="https://github.com/multiagentsystem/multi-agent-system",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.3",
            "pytest-asyncio>=0.21.1",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
            "pre-commit>=3.0.0",
        ],
        "docs": [
            "sphinx>=7.0.0",
            "sphinx-rtd-theme>=1.3.0",
            "myst-parser>=2.0.0",
        ],
        "monitoring": [
            "prometheus-client>=0.19.0",
            "grafana-api>=1.0.3",
        ],
        "ml": [
            "torch>=2.1.1",
            "transformers>=4.36.0",
            "sentence-transformers>=2.2.2",
            "scikit-learn>=1.3.2",
        ]
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: System :: Distributed Computing",
    ],
    keywords="multi-agent, artificial-intelligence, distributed-systems, coordination, communication",
    entry_points={
        "console_scripts": [
            "multi-agent-system=src.main:main",
            "mas-cli=cli.main:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json", "*.md", "*.txt"],
    },
    zip_safe=False,
    project_urls={
        "Bug Reports": "https://github.com/multiagentsystem/multi-agent-system/issues",
        "Source": "https://github.com/multiagentsystem/multi-agent-system",
        "Documentation": "https://multi-agent-system.readthedocs.io/",
    },
)