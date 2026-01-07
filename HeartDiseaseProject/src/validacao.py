#Módulo para validação do modelo.

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import warnings

warnings.filterwarnings('ignore')

from src.config import *

class ValidacaoModelo:
    """Classe para validação do modelo K-means."""

    def __init__(self, modelo_kmeans):
        """
        Inicializa o validador.

        Parâmetros:
        -----------
        modelo_kmeans : KMeansCardiaco
            Modelo K-means treinado
        """
        self.modelo = modelo_kmeans
        self.resultados = {}
        self.predicoes_validacao = None

    def validar_teste(self, X_teste, y_teste):
        """
        Valida o modelo no conjunto de teste.

        Parâmetros:
        -----------
        X_teste : array-like
            Features de teste
        y_teste : array-like
            Labels de teste

        Retorna:
        --------
        dict
            Métricas de validação
        """
        print(f"\n{'=' * 60}")
        print("VALIDAÇÃO NO CONJUNTO DE TESTE")
        print('=' * 60)

        # Fazer predições
        predicoes = self.modelo.prever(X_teste)

        # Calcular métricas básicas
        acuracia = accuracy_score(y_teste, predicoes)

        # Relatório de classificação
        print("\nRelatório de Classificação:")
        print(classification_report(y_teste, predicoes,
                                    target_names=['Sem Doença', 'Com Doença']))

        # Salvar resultados
        self.resultados['teste'] = {
            'acuracia': acuracia,
            'predicoes': predicoes,
            'verdadeiros': y_teste.values if hasattr(y_teste, 'values') else y_teste
        }

        return self.resultados['teste']

    def predizer_validacao(self, X_validacao, salvar_caminho=None):
        """
        Faz predições no conjunto de validação.

        Parâmetros:
        -----------
        X_validacao : array-like
            Features de validação
        salvar_caminho : str, opcional
            Caminho para salvar predições

        Retorna:
        --------
        array
            Predições
        """
        print(f"\n{'=' * 60}")
        print("PREDIÇÃO NO CONJUNTO DE VALIDAÇÃO (1000 exemplos)")
        print('=' * 60)

        # Fazer predições
        predicoes, probabilidades = self.modelo.prever_com_probabilidades(X_validacao)
        self.predicoes_validacao = predicoes

        # Estatísticas das predições
        contagem_classes = np.bincount(predicoes)
        total_predicoes = len(predicoes)

        print(f"\nDistribuição das predições:")
        print(f"  Classe 0 (Sem doença): {contagem_classes[0]} "
              f"({contagem_classes[0] / total_predicoes * 100:.1f}%)")
        print(f"  Classe 1 (Com doença): {contagem_classes[1]} "
              f"({contagem_classes[1] / total_predicoes * 100:.1f}%)")

        # Salvar predições
        if salvar_caminho is None:
            salvar_caminho = RESULTS_DIR / "predicoes_validacao.csv"

        df_predicoes = pd.DataFrame({
            'ID_Instancia': range(1, len(predicoes) + 1),
            'DoençaCardíaca_Predita': predicoes,
            'Probabilidade_Doença': probabilidades,
            'Confiança': np.maximum(probabilidades, 1 - probabilidades)  # Confiança da predição
        })

        df_predicoes.to_csv(salvar_caminho, index=False)
        print(f"\nPredições salvas em: {salvar_caminho}")

        # Exemplo das primeiras predições
        print("\nPrimeiras 10 predições:")
        print(df_predicoes.head(10).to_string(index=False))

        return predicoes, probabilidades

    def analisar_erros(self, X_teste, y_teste):
        """
        Analisa erros do modelo.

        Parâmetros:
        -----------
        X_teste : DataFrame ou array
            Features de teste
        y_teste : array
            Labels verdadeiros de teste
        """
        if 'teste' not in self.resultados:
            print("Execute primeiro validar_teste()")
            return

        predicoes = self.resultados['teste']['predicoes']

        # Identificar falsos positivos e falsos negativos
        falsos_positivos = np.where((predicoes == 1) & (y_teste == 0))[0]
        falsos_negativos = np.where((predicoes == 0) & (y_teste == 1))[0]

        print(f"\n{'=' * 60}")
        print("ANÁLISE DE ERROS")
        print('=' * 60)
        print(f"Falsos Positivos: {len(falsos_positivos)} ({len(falsos_positivos) / len(predicoes) * 100:.1f}%)")
        print(f"Falsos Negativos: {len(falsos_negativos)} ({len(falsos_negativos) / len(predicoes) * 100:.1f}%)")

        # Análise de falsos positivos
        if len(falsos_positivos) > 0 and hasattr(X_teste, 'iloc'):
            print(f"\nCaracterísticas médias dos Falsos Positivos:")
            X_fp = X_teste.iloc[falsos_positivos]
            print(f"  Número de amostras: {len(X_fp)}")

            # Calcular médias das principais features
            features_principais = ['PressaoAlta', 'ColesterolAlto', 'IMC', 'Idade', 'SaudeGeral']
            for feature in features_principais:
                if feature in X_teste.columns:
                    media_fp = X_fp[feature].mean()
                    print(f"  {feature}: {media_fp:.2f}")

        # Análise de falsos negativos
        if len(falsos_negativos) > 0 and hasattr(X_teste, 'iloc'):
            print(f"\nCaracterísticas médias dos Falsos Negativos:")
            X_fn = X_teste.iloc[falsos_negativos]
            print(f"  Número de amostras: {len(X_fn)}")

            for feature in features_principais:
                if feature in X_teste.columns:
                    media_fn = X_fn[feature].mean()
                    print(f"  {feature}: {media_fn:.2f}")