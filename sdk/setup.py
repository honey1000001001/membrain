from setuptools import setup, find_packages

setup(
    name="membrain-sdk",
    version="0.1.0",
    description="Python SDK for the MemBrain memory API",
    packages=find_packages(),
    python_requires=">=3.11",
    install_requires=[
        "httpx>=0.27",
        "pydantic>=2.0",
        "structlog>=24.0",
    ],
)
