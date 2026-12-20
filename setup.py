from pathlib import Path
from setuptools import setup
import pkg_resources


with open(Path(__file__).parent / "requirements.txt") as fid:
    requirements = [str(r) for r in pkg_resources.parse_requirements(fid)]

setup(
    license="LicenseRef-MITNC-1.0",
    license_files=["LICENSE"],
    name="mlx-moe",
    version="0.0.2",
    description="A tool to generate text with mlx-moe model.",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="Your Name",
    author_email="your.email@example.com",
    url="https://github.com/yourusername/yourproject",
    install_requires=requirements,
    packages=[
        "mlx_moe",
    ],
    python_requires=">=3.8",
)
