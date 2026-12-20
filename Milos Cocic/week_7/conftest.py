"""Mala referenca za probu ako nema GPU-a (kao u Nedelji 5) i izbor verzije norme: W7_NORMA=fused python -m pytest test_model.py"""
import os, subprocess, sys
import torch
import norma

if (os.environ.get("W5_PROBA") == "1" or not torch.cuda.is_available()) and not os.path.exists("referenca_proba/meta.json"):
    subprocess.run([sys.executable, "referenca.py", "--proba"], check=True, stdout=subprocess.DEVNULL)
norma.postavi(os.environ.get("W7_NORMA", "original"))


def pytest_report_header():
    return f"RMSNorm: {norma.trenutna()}"
