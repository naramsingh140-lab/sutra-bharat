from setuptools import setup, find_packages

setup(
    name="sutra-bharat",
    version="11.0.0",
    description="Sutra: Indian AI-First Hinglish Programming Language",
    packages=find_packages(include=["sutra*"]),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pillow>=9.5.0",
        "matplotlib>=3.7.0",
        "openpyxl>=3.1.0",
        "pypdf>=3.0.0",
        "beautifulsoup4>=4.12.0",
    ],
    package_data={"sutra": ["*.h", "*.c", "*.so"]},
    entry_points={
        "console_scripts": [
            "sutra=sutra.cli:main",
        ],
    },
)
