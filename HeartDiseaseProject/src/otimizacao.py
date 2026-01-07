#Módulo para otimização de hiperparâmetros.

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import make_scorer, f1_score, silhouette_score
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

from src.config import *


class OtimizadorKMeans:
    """Classe para otimização de hiperparâmetros do K-means."""

    def __init__(self, X_treino, y_treino):
        """Parâmetros:
        -----------
        X_treino : array-like
            Features de treino
        y_treino : array-like
            Labels de treino
        """
        self.X_treino = X_treino
        self.y_treino = y_treino
        self.melhor_modelo = None
        self.melhores_parametros = {}
        self.resultados_otimizacao = None

    def encontrar_melhor_k_silhouette(self, k_range=range(2, 11)):
        """
        Encontra melhor k usando silhouette score.

        Parâmetros:
        -----------
        k_range : range
            Range de valores k para testar

        Retorna:
        --------
        dict
            Resultados para cada k
        """
        print(f"\n{'=' * 60}")
        print("OTIMIZAÇÃO DO NÚMERO DE CLUSTERS (k)")
        print('=' * 60)

        silhouette_scores = []
        inercias = []

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=SEED, n_init=10)
            labels = kmeans.fit_predict(self.X_treino)

            # Calcular silhouette score
            if len(np.unique(labels)) > 1:  # Precisa de pelo menos 2 clusters
                silhouette_avg = silhouette_score(self.X_treino, labels)
            else:
                silhouette_avg = -1

            silhouette_scores.append(silhouette_avg)
            inercias.append(kmeans.inertia_)

            print(f"k = {k:2d}: Silhouette = {silhouette_avg:.4f}, "
                  f"Inércia = {kmeans.inertia_:.2f}")

        # Encontrar melhor k (maior silhouette)
        melhor_idx = np.argmax(silhouette_scores)
        melhor_k = k_range[melhor_idx]

        print(f"\nMelhor k encontrado: {melhor_k} "
              f"(Silhouette = {silhouette_scores[melhor_idx]:.4f})")

        # Plotar resultados
        self.plotar_curva_cotovelo_silhouette(k_range, inercias, silhouette_scores)

        return {
            'k_range': list(k_range),
            'silhouette_scores': silhouette_scores,
            'inercias': inercias,
            'melhor_k': melhor_k
        }

    def plotar_curva_cotovelo_silhouette(self, k_range, inercias, silhouette_scores):

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Curva do cotovelo
        ax1.plot(k_range, inercias, 'bo-', linewidth=2, markersize=8)
        ax1.set_xlabel('Número de Clusters (k)', fontsize=12)
        ax1.set_ylabel('Inércia', fontsize=12)
        ax1.set_title('Curva do Cotovelo', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)

        # Marcar possível "cotovelo"
        diferencas = np.diff(inercias)
        diferencas_relativas = diferencas[1:] / diferencas[:-1]
        if len(diferencas_relativas) > 0:
            possivel_cotovelo = k_range[np.argmax(diferencas_relativas) + 2]
            ax1.axvline(x=possivel_cotovelo, color='r', linestyle='--',
                        alpha=0.7, label=f'Possível cotovelo: k={possivel_cotovelo}')
            ax1.legend()

        # Silhouette scores
        ax2.plot(k_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
        ax2.set_xlabel('Número de Clusters (k)', fontsize=12)
        ax2.set_ylabel('Silhouette Score', fontsize=12)
        ax2.set_title('Silhouette Score', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # Marcar melhor k
        melhor_idx = np.argmax(silhouette_scores)
        melhor_k = k_range[melhor_idx]
        ax2.axvline(x=melhor_k, color='g', linestyle='--',
                    alpha=0.7, label=f'Melhor k: {melhor_k}')
        ax2.legend()

        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "otimizacao_k.png", dpi=300, bbox_inches='tight')
        plt.show()

    def grid_search_parametros(self, parametros_grid=None, cv=5):

        #Realiza grid search para otimização de parâmetros.
        if parametros_grid is None:
            parametros_grid = {
                'n_clusters': [2, 3, 4, 5],
                'init': ['k-means++', 'random'],
                'n_init': [10, 20, 30],
                'max_iter': [100, 200, 300],
                'algorithm': ['lloyd', 'elkan']
            }

        print(f"\n{'=' * 60}")
        print("GRID SEARCH PARA OTIMIZAÇÃO DE PARÂMETROS")
        print('=' * 60)

        # Função de scoring personalizada (baseada em F1 após mapeamento)
        def scorer_kmeans(estimator, X, y_true):
            labels = estimator.fit_predict(X)

            # Mapear clusters para classes (maioria)
            mapeamento = {}
            for cluster_id in np.unique(labels):
                indices_cluster = np.where(labels == cluster_id)[0]
                if len(indices_cluster) > 0:
                    classes_cluster = y_true[indices_cluster]
                    classe_maioritaria = np.bincount(classes_cluster).argmax()
                    mapeamento[cluster_id] = classe_maioritaria

            # Fazer predições
            predicoes = np.array([mapeamento[label] for label in labels])

            # Calcular F1-score
            return f1_score(y_true, predicoes, zero_division=0)

        # Criar modelo base
        kmeans_base = KMeans(random_state=SEED)

        # Grid search
        grid_search = GridSearchCV(
            estimator=kmeans_base,
            param_grid=parametros_grid,
            scoring=make_scorer(scorer_kmeans, needs_proba=False),
            cv=cv,
            n_jobs=-1,
            verbose=1
        )

        print("Executando Grid Search...")
        grid_search.fit(self.X_treino, self.y_treino)

        self.melhor_modelo = grid_search.best_estimator_
        self.melhores_parametros = grid_search.best_params_
        self.resultados_otimizacao = grid_search.cv_results_

        print(f"\nMelhores parâmetros encontrados:")
        for param, valor in self.melhores_parametros.items():
            print(f"  {param}: {valor}")

        print(f"\nMelhor score (F1 médio): {grid_search.best_score_:.4f}")

        # Salvar resultados
        self.salvar_resultados_grid()

        return self.melhores_parametros

    def salvar_resultados_grid(self):
        """Salva resultados do grid search."""
        if self.resultados_otimizacao is None:
            return

        # Converter resultados para DataFrame
        df_resultados = pd.DataFrame(self.resultados_otimizacao)

        # Selecionar colunas importantes
        colunas_interesse = [col for col in df_resultados.columns
                             if col.startswith('param_') or
                             col in ['mean_test_score', 'std_test_score', 'rank_test_score']]

        df_resultados = df_resultados[colunas_interesse].copy()

        # Renomear colunas
        df_resultados.columns = [col.replace('param_', '') for col in df_resultados.columns]

        # Ordenar por rank
        df_resultados = df_resultados.sort_values('rank_test_score')

        # Salvar em CSV
        caminho_csv = RESULTS_DIR / "resultados_grid_search.csv"
        df_resultados.to_csv(caminho_csv, index=False, encoding='utf-8')

        # Salvar resumo em texto
        caminho_txt = RESULTS_DIR / "resumo_otimizacao.txt"
        with open(caminho_txt, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("RESUMO DA OTIMIZAÇÃO DE HIPERPARÂMETROS\n")
            f.write("=" * 60 + "\n\n")

            f.write("MELHORES PARÂMETROS ENCONTRADOS:\n")
            f.write("-" * 40 + "\n")
            for param, valor in self.melhores_parametros.items():
                f.write(f"{param}: {valor}\n")

            f.write(
                f"\nMELHOR SCORE (F1): {self.resultados_otimizacao['mean_test_score'][self.resultados_otimizacao['rank_test_score'] == 1][0]:.4f}\n")

            f.write("\nTOP 5 COMBINAÇÕES DE PARÂMETROS:\n")
            f.write("-" * 40 + "\n")

            for i in range(min(5, len(df_resultados))):
                f.write(f"\nCombinação #{i + 1}:\n")
                linha = df_resultados.iloc[i]
                for col in df_resultados.columns:
                    if col not in ['mean_test_score', 'std_test_score', 'rank_test_score']:
                        f.write(f"  {col}: {linha[col]}\n")
                f.write(f"  Score: {linha['mean_test_score']:.4f} (±{linha['std_test_score']:.4f})\n")

        print(f"Resultados da otimização salvos em:\n"
              f"  - {caminho_csv}\n"
              f"  - {caminho_txt}")

    def analisar_sensibilidade_parametros(self):

        #Analisa sensibilidade do modelo a diferentes parâmetros.
        print(f"\n{'=' * 60}")
        print("ANÁLISE DE SENSIBILIDADE DOS PARÂMETROS")
        print('=' * 60)

        resultados_sensibilidade = []

        # Testar diferentes números de clusters
        for k in [2, 3, 4, 5]:
            kmeans = KMeans(n_clusters=k, random_state=SEED, n_init=10)
            labels = kmeans.fit_predict(self.X_treino)

            # Mapear clusters para classes
            mapeamento = {}
            for cluster_id in np.unique(labels):
                indices_cluster = np.where(labels == cluster_id)[0]
                if len(indices_cluster) > 0:
                    classes_cluster = self.y_treino[indices_cluster]
                    classe_maioritaria = np.bincount(classes_cluster).argmax()
                    mapeamento[cluster_id] = classe_maioritaria

            # Calcular métricas
            predicoes = np.array([mapeamento[label] for label in labels])
            f1 = f1_score(self.y_treino, predicoes, zero_division=0)

            resultados_sensibilidade.append({
                'parametro': 'n_clusters',
                'valor': k,
                'f1_score': f1,
                'inercia': kmeans.inertia_
            })

        # Testar diferentes métodos de inicialização
        for init in ['k-means++', 'random']:
            kmeans = KMeans(n_clusters=2, init=init, random_state=SEED, n_init=10)
            labels = kmeans.fit_predict(self.X_treino)

            # Mapear clusters para classes
            mapeamento = {}
            for cluster_id in np.unique(labels):
                indices_cluster = np.where(labels == cluster_id)[0]
                if len(indices_cluster) > 0:
                    classes_cluster = self.y_treino[indices_cluster]
                    classe_maioritaria = np.bincount(classes_cluster).argmax()
                    mapeamento[cluster_id] = classe_maioritaria

            # Calcular métricas
            predicoes = np.array([mapeamento[label] for label in labels])
            f1 = f1_score(self.y_treino, predicoes, zero_division=0)

            resultados_sensibilidade.append({
                'parametro': 'init',
                'valor': init,
                'f1_score': f1,
                'inercia': kmeans.inertia_
            })

        # Converter para DataFrame
        df_sensibilidade = pd.DataFrame(resultados_sensibilidade)

        # Plotar resultados
        self.plotar_sensibilidade(df_sensibilidade)

        return df_sensibilidade

    def plotar_sensibilidade(self, df_sensibilidade):

        #Plota análise de sensibilidade.
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # F1-score por parâmetro
        for param in df_sensibilidade['parametro'].unique():
            df_param = df_sensibilidade[df_sensibilidade['parametro'] == param]

            if param == 'n_clusters':
                axes[0].plot(df_param['valor'], df_param['f1_score'], 'o-',
                             label=param, linewidth=2, markersize=8)
            else:
                # Para parâmetros categóricos, usar gráfico de barras
                x_pos = range(len(df_param))
                axes[1].bar(x_pos, df_param['f1_score'], alpha=0.7, label=param)
                axes[1].set_xticks(x_pos)
                axes[1].set_xticklabels(df_param['valor'])

        axes[0].set_xlabel('Número de Clusters (k)', fontsize=12)
        axes[0].set_ylabel('F1-Score', fontsize=12)
        axes[0].set_title('Sensibilidade ao Número de Clusters', fontsize=13, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].set_xlabel('Método de Inicialização', fontsize=12)
        axes[1].set_ylabel('F1-Score', fontsize=12)
        axes[1].set_title('Sensibilidade ao Método de Inicialização', fontsize=13, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        axes[1].legend()

        plt.suptitle('Análise de Sensibilidade dos Parâmetros', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "sensibilidade_parametros.png", dpi=300, bbox_inches='tight')
        plt.show()