from typing import List

from setuptools import find_packages, setup

HYPHEN_E_DOT = "-e ."


def get_requirements(file_path: str) -> List[str]:
    """Return package requirements from file_path, excluding '-e .'."""
    requirements: List[str] = []
    with open(file_path, encoding="utf-8") as file_obj:
        for line in file_obj:
            req = line.strip()
            if not req or req.startswith("#") or req == HYPHEN_E_DOT:
                continue
            requirements.append(req)
    return requirements


setup(
    name="mlproject",
    version="0.0.1",
    author="KenGonsalves",
    author_email="ken.r.gonsalves18@gmail.com",
    packages=find_packages(),
    install_requires=get_requirements("requirements.txt"),
)
