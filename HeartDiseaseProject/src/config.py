"""
Configurações do projeto.
"""

import os
from pathlib import Path

# Diretórios do projeto
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dados"
RESULTS_DIR = BASE_DIR / "resultados"
MODELS_DIR = BASE_DIR / "modelos"
SRC_DIR = BASE_DIR / "src"

# Criar diretórios se não existirem
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Configurações dos dados
NOME_ARQUIVO_TREINO = "heart_disease_health_indicators.csv"
NOME_ARQUIVO_VALIDACAO = "heart_disease_health_indicators_BRFSS2015.xlsx"

# Configurações do modelo
SEED = 42
TEST_SIZE = 0.3
N_CLUSTERS = 2
N_INIT = 10
MAX_ITER = 300

# Nomes das features
FEATURES_PT = [
    'DoençaCardíaca', 'PressaoAlta', 'ColesterolAlto', 'VerificacaoColesterol',
    'IMC', 'Fumante', 'AVC', 'Diabetes', 'AtividadeFisica', 'Frutas',
    'Vegetais', 'ConsumoAlcoolPesado', 'PlanoSaude', 'SemMedicoCusto',
    'SaudeGeral', 'SaudeMental', 'SaudeFisica', 'DificuldadeAndar',
    'Sexo', 'Idade', 'Educacao', 'Renda'
]

# Tipos das features
FEATURES_TIPOS = {
    'PressaoAlta': 'binario',
    'ColesterolAlto': 'binario',
    'VerificacaoColesterol': 'binario',
    'IMC': 'continuo',
    'Fumante': 'binario',
    'AVC': 'binario',
    'Diabetes': 'categorico',
    'AtividadeFisica': 'binario',
    'Frutas': 'binario',
    'Vegetais': 'binario',
    'ConsumoAlcoolPesado': 'binario',
    'PlanoSaude': 'binario',
    'SemMedicoCusto': 'binario',
    'SaudeGeral': 'ordinal',
    'SaudeMental': 'continuo',
    'SaudeFisica': 'continuo',
    'DificuldadeAndar': 'binario',
    'Sexo': 'binario',
    'Idade': 'categorico',
    'Educacao': 'ordinal',
    'Renda': 'ordinal'
}