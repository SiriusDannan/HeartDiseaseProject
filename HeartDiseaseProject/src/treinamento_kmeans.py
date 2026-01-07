# -*- coding: utf-8 -*-
"""
Módulo para treinamento do modelo K-means.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
import pickle
import os

from src.config import *


class KMeansCardiaco:
    """Classe para treinamento e uso do K-means para doença cardíaca."""

    def __init__(self, n_clusters=N_CLUSTERS, random_state=SEED):
        """
        Inicializa o modelo K-means.

        Parâmetros:
        -----------
        n_clusters : int
            Número de clusters
        random_state : int
            Semente para reprodutibilidade
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.modelo = None
        self.mapeamento_clusters = {}
        self.centroides = None
        self.inercia = None
        self.labels_treino = None

    def treinar(self, X_treino, y_treino, n_init=N_INIT, max_iter=MAX_ITER):
        """
        Treina o modelo K-means.

        Parâmetros:
        -----------
        X_treino : array-like
            Features de treino
        y_treino : array-like
            Labels de treino
        n_init : int
            Número de inicializações
        max_iter : int
            Número máximo de iterações

        Retorna:
        --------
        self
        """
        print(f"\n{'=' * 60}")
        print("TREINAMENTO DO MODELO K-MEANS")
        print('=' * 60)

        # Treinar K-means
        self.modelo = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=n_init,
            max_iter=max_iter,
            init='k-means++'
        )

        print("Treinando modelo...")
        self.modelo.fit(X_treino)
        self.labels_treino = self.modelo.labels_
        self.centroides = self.modelo.cluster_centers_
        self.inercia = self.modelo.inertia_

        print(f"Inércia do modelo: {self.inercia:.2f}")
        print(f"Número de iterações realizadas: {self.modelo.n_iter_}")

        # Mapear clusters para classes
        self.mapear_clusters_para_classes(y_treino)

        return self

    def mapear_clusters_para_classes(self, y_treino):
        """
        Mapeia clusters para classes baseado na maioria.

        Parâmetros:
        -----------
        y_treino : array-like
            Labels verdadeiros
        """
        print("\nMapeando clusters para classes...")

        for cluster_id in range(self.n_clusters):
            # Encontrar índices dos pontos neste cluster
            indices_cluster = np.where(self.labels_treino == cluster_id)[0]

            if len(indices_cluster) == 0:
                self.mapeamento_clusters[cluster_id] = 0
                print(f"  Cluster {cluster_id}: vazio -> mapeado para classe 0")
                continue

            # Determinar classe majoritária
            classes_no_cluster = y_treino.iloc[indices_cluster] if hasattr(y_treino, 'iloc') else y_treino[
                indices_cluster]
            contagem_classes = np.bincount(classes_no_cluster)

            # Garantir que temos contagem para ambas as classes
            if len(contagem_classes) < 2:
                contagem_classes = np.append(contagem_classes, [0] * (2 - len(contagem_classes)))

            classe_maioritaria = np.argmax(contagem_classes)
            proporcao = contagem_classes[classe_maioritaria] / len(indices_cluster)

            self.mapeamento_clusters[cluster_id] = classe_maioritaria

            print(f"  Cluster {cluster_id}: {len(indices_cluster)} amostras, "
                  f"{contagem_classes[0]} classe 0, {contagem_classes[1]} classe 1, "
                  f"mapeado para classe {classe_maioritaria} ({proporcao:.1%})")

    def prever(self, X):
        """
        Faz predições usando o modelo treinado.

        Parâmetros:
        -----------
        X : array-like
            Dados para predição

        Retorna:
        --------
        array
            Predições
        """
        if self.modelo is None:
            raise ValueError("Modelo não treinado. Chame o método treinar() primeiro.")

        # Prever clusters
        clusters_preditos = self.modelo.predict(X)

        # Mapear clusters para classes
        predicoes = np.array([self.mapeamento_clusters[cluster] for cluster in clusters_preditos])

        return predicoes

    def prever_com_probabilidades(self, X):
        """
        Faz predições com probabilidades estimadas.

        Parâmetros:
        -----------
        X : array-like
            Dados para predição

        Retorna:
        --------
        tuple
            (predicoes, probabilidades)
        """
        # Calcular distâncias a todos os centroides
        distancias = self.modelo.transform(X)

        # Converter distâncias em "probabilidades" usando softmax inverso
        # Distâncias menores = maior probabilidade de pertencer ao cluster
        scores = 1 / (1 + distancias)

        # Normalizar scores para soma = 1 por amostra
        scores_normalizados = scores / scores.sum(axis=1, keepdims=True)

        # Para classe 1, somar probabilidades de clusters mapeados para 1
        clusters_classe_1 = [k for k, v in self.mapeamento_clusters.items() if v == 1]
        probabilidades_classe_1 = scores_normalizados[:, clusters_classe_1].sum(axis=1)

        # Prever classe baseada no limiar de 0.5
        predicoes = (probabilidades_classe_1 >= 0.5).astype(int)

        return predicoes, probabilidades_classe_1

    def analisar_clusters(self, X, y, nomes_features):

        #Analisa características dos clusters.

        print(f"\n{'=' * 60}")
        print("ANÁLISE DOS CLUSTERS")
        print('=' * 60)

        for cluster_id in range(self.n_clusters):
            indices_cluster = np.where(self.labels_treino == cluster_id)[0]

            if len(indices_cluster) == 0:
                continue

            print(f"\nCluster {cluster_id} (classe {self.mapeamento_clusters[cluster_id]}):")
            print(f"  Tamanho: {len(indices_cluster)} amostras ({len(indices_cluster) / len(X) * 100:.1f}%)")

            # Média das features neste cluster
            X_cluster = X.iloc[indices_cluster] if hasattr(X, 'iloc') else X[indices_cluster]

            print("  Características médias (top 5 mais distintas):")

            # Calcular diferença em relação à média global
            if hasattr(X, 'mean'):
                media_global = X.mean()
                media_cluster = X_cluster.mean()
            else:
                media_global = np.mean(X, axis=0)
                media_cluster = np.mean(X_cluster, axis=0)

            diferencas = np.abs(media_cluster - media_global)

            # Identificar features com maiores diferenças
            if len(nomes_features) == len(diferencas):
                indices_top5 = np.argsort(diferencas)[-5:][::-1]

                for idx in indices_top5:
                    feature_nome = nomes_features[idx] if idx < len(nomes_features) else f"Feature_{idx}"
                    print(f"    {feature_nome}: {media_cluster[idx]:.2f} "
                          f"(global: {media_global[idx]:.2f}, diff: {diferencas[idx]:.2f})")

    def salvar_modelo(self, caminho=None):

        #Salva o modelo treinado.

        if caminho is None:
            caminho = MODELS_DIR / "modelo_kmeans.pkl"

        dados_modelo = {
            'modelo': self.modelo,
            'mapeamento_clusters': self.mapeamento_clusters,
            'n_clusters': self.n_clusters,
            'random_state': self.random_state,
            'centroides': self.centroides,
            'inercia': self.inercia
        }

        with open(caminho, 'wb') as f:
            pickle.dump(dados_modelo, f)

        print(f"Modelo salvo em: {caminho}")

    def carregar_modelo(self, caminho=None):

        #Carrega um modelo salvo.

        if caminho is None:
            caminho = MODELS_DIR / "modelo_kmeans.pkl"

        with open(caminho, 'rb') as f:
            dados_modelo = pickle.load(f)

        self.modelo = dados_modelo['modelo']
        self.mapeamento_clusters = dados_modelo['mapeamento_clusters']
        self.n_clusters = dados_modelo['n_clusters']
        self.random_state = dados_modelo['random_state']
        self.centroides = dados_modelo['centroides']
        self.inercia = dados_modelo['inercia']

        print(f"Modelo carregado de: {caminho}")
        return self