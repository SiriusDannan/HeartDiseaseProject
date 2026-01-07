#Módulo para pré-processamento dos dados.

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')

from src.config import *


class Preprocessador:
    """Classe para pré-processamento de dados de saúde cardíaca."""

    def __init__(self, metodo_normalizacao='z-score'):

        #Inicializa o preprocessador.

        self.metodo_normalizacao = metodo_normalizacao
        self.normalizador = None
        self.features_numericas = None
        self.estatisticas_treino = {}

    def carregar_dados_treino(self, caminho=None):

        #Carrega dados de treino.

        if caminho is None:
            caminho = DATA_DIR / NOME_ARQUIVO_TREINO

        print(f"Carregando dados de treino de: {caminho}")
        dados = pd.read_csv(caminho)

        # Verificar se precisa renomear colunas
        if 'HeartDiseaseorAttack' in dados.columns:
            dados = dados.rename(columns={
                'HeartDiseaseorAttack': 'DoençaCardíaca',
                'HighBP': 'PressaoAlta',
                'HighChol': 'ColesterolAlto',
                'CholCheck': 'VerificacaoColesterol',
                'BMI': 'IMC',
                'Smoker': 'Fumante',
                'Stroke': 'AVC',
                'Diabetes': 'Diabetes',
                'PhysActivity': 'AtividadeFisica',
                'Fruits': 'Frutas',
                'Veggies': 'Vegetais',
                'HvyAlcoholConsump': 'ConsumoAlcoolPesado',
                'AnyHealthcare': 'PlanoSaude',
                'NoDocbcCost': 'SemMedicoCusto',
                'GenHlth': 'SaudeGeral',
                'MentHlth': 'SaudeMental',
                'PhysHlth': 'SaudeFisica',
                'DiffWalk': 'DificuldadeAndar',
                'Sex': 'Sexo',
                'Age': 'Idade',
                'Education': 'Educacao',
                'Income': 'Renda'
            })

        print(f"Shape dos dados: {dados.shape}")
        print(f"Colunas: {list(dados.columns)}")
        print(f"Distribuição da variável alvo:")
        print(dados['DoençaCardíaca'].value_counts(normalize=True))

        return dados

    def carregar_dados_validacao(self, caminho=None):

        #Carrega dados de validação.

        if caminho is None:
            caminho = DATA_DIR / NOME_ARQUIVO_VALIDACAO

        print(f"Carregando dados de validação de: {caminho}")

        if str(caminho).endswith('.xlsx'):
            dados = pd.read_excel(caminho, header=None)
            # O arquivo de validação não tem cabeçalho
            dados.columns = FEATURES_PT
        else:
            dados = pd.read_csv(caminho)

        print(f"Shape dos dados de validação: {dados.shape}")
        return dados

    def identificar_features_numericas(self, dados):

        #Identifica features numéricas para normalização.

        features_numericas = []

        for coluna in dados.columns:
            if coluna != 'DoençaCardíaca':
                if dados[coluna].dtype in ['int64', 'float64']:
                    features_numericas.append(coluna)
                elif dados[coluna].nunique() > 2:  # Considerar categóricas com mais de 2 valores como numéricas
                    features_numericas.append(coluna)

        self.features_numericas = features_numericas
        return features_numericas

    def preparar_dados_treino(self, dados, test_size=TEST_SIZE, seed=SEED):

        #Prepara dados para treinamento.

        # Separar features e target
        X = dados.drop('DoençaCardíaca', axis=1)
        y = dados['DoençaCardíaca']

        # Identificar features numéricas
        features_numericas = self.identificar_features_numericas(X)
        print(f"Features numéricas identificadas: {len(features_numericas)}")

        # Salvar estatísticas antes da normalização
        for feature in features_numericas:
            self.estatisticas_treino[feature] = {
                'media': X[feature].mean(),
                'desvio_padrao': X[feature].std(),
                'min': X[feature].min(),
                'max': X[feature].max()
            }

        # Dividir em treino e teste (70/30)
        X_treino, X_teste, y_treino, y_teste = train_test_split(
            X, y,
            test_size=test_size,
            random_state=seed,
            stratify=y
        )

        print(f"\nDivisão dos dados (70/30):")
        print(f"  Treino: {X_treino.shape[0]} amostras")
        print(f"  Teste: {X_teste.shape[0]} amostras")

        # Normalizar apenas features numéricas
        X_treino_norm = X_treino.copy()
        X_teste_norm = X_teste.copy()

        if self.metodo_normalizacao == 'z-score':
            self.normalizador = StandardScaler()
        else:
            self.normalizador = MinMaxScaler()

        # Ajustar normalizador apenas nos dados de treino
        X_treino_norm[features_numericas] = self.normalizador.fit_transform(
            X_treino[features_numericas]
        )

        # Transformar dados de teste com o mesmo normalizador
        X_teste_norm[features_numericas] = self.normalizador.transform(
            X_teste[features_numericas]
        )

        print(f"\nNormalização ({self.metodo_normalizacao}) aplicada com sucesso.")

        return X_treino_norm, X_teste_norm, y_treino, y_teste

    def preparar_dados_validacao(self, dados):

        #Prepara dados de validação.

        if 'DoençaCardíaca' in dados.columns:
            X = dados.drop('DoençaCardíaca', axis=1)
            y = dados['DoençaCardíaca']
        else:
            X = dados
            y = None

        # Aplicar mesma normalização usada no treino
        X_norm = X.copy()

        if self.features_numericas is not None and self.normalizador is not None:
            X_norm[self.features_numericas] = self.normalizador.transform(
                X[self.features_numericas]
            )

        return X_norm, y

    def analisar_distribuicoes(self, dados, coluna_alvo='DoençaCardíaca'):

        #Analisa distribuições das features.

        print("\n" + "=" * 60)
        print("ANÁLISE DE DISTRIBUIÇÕES")
        print("=" * 60)

        features = [col for col in dados.columns if col != coluna_alvo]

        for feature in features:
            print(f"\n{feature}:")
            print(f"  Tipo: {dados[feature].dtype}")
            print(f"  Valores únicos: {dados[feature].nunique()}")
            print(f"  Valores faltantes: {dados[feature].isnull().sum()}")

            if dados[feature].dtype in ['int64', 'float64']:
                print(f"  Média: {dados[feature].mean():.2f}")
                print(f"  Desvio padrão: {dados[feature].std():.2f}")
                print(f"  Min: {dados[feature].min()}, Max: {dados[feature].max()}")