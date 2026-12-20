"""Bez GPU-a (ili uz W5_PROBA=1) testovi koriste malu nasumicnu verziju modela; ovde se njena referenca napravi ako fali."""
import os, subprocess, sys
import torch

if (os.environ.get("W5_PROBA") == "1" or not torch.cuda.is_available()) and not os.path.exists("referenca_proba/meta.json"):
    subprocess.run([sys.executable, "referenca.py", "--proba"], check=True, stdout=subprocess.DEVNULL)
