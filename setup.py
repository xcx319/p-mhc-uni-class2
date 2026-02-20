from setuptools import setup, find_packages

setup(
    name="munis_esmc",
    version="2.0.0",
    author="Munis-ESMC",
    description="Epitope prediction with ESM C backbone (no-flank variant)",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0",
        "pytorch-lightning>=2.0",
        "scikit-learn",
        "pandas",
        "biopython",
        "pyyaml",
        "tqdm",
        "esm",  # evolutionaryscale/esm
    ],
)
