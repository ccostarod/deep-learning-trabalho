import os
import json
import random
from pathlib import Path
import yaml
import numpy as np
import torch

def load_config(config_path: str) -> dict:
    """
    Carrega o arquivo config.yaml e retorna um dicionário Python.
    """
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config

def set_seed(seed: int) -> None:
    """
    Definição de uma Seed para tornar os experimentos reprodutíveis.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device() -> torch.device:
    """
    Retorna o dispositivo usado pelo pytorch para executar o experimento.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    
    return torch.device("cpu")
