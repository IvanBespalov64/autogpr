import setuptools

with open("README.md", "r") as readme_reader:
    description = readme_reader.read()

setuptools.setup(
    name="autogpr",
    version="0.0.2",
    install_requires=[
        'gpflow',
        'numpy<2',
        'psutil',
        'tqdm',
        'pandas',
        'scikit-learn',
        'xgboost'
    ],
    description=description
)
