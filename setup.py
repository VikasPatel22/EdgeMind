from setuptools import setup, find_packages

setup(
    name="edgemind-ai",
    version="0.1.1",
    author="EdgeMind Contributors",
    packages=find_packages(),
    entry_points={
        "console_scripts": [
            "edgemind=edgemind.cli:main",
        ],
    },
)
