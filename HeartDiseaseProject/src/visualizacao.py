#Módulo para visualização de dados e resultados.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import warnings

warnings.filterwarnings('ignore')

from src.config import *


class VisualizacaoDados:
    """Classe para visualização de dados e resultados."""

    def __init__(self):
        """Inicializa a classe de visualização."""
        plt.style.use('seaborn-v0_8-darkgrid')
        self.paleta_cores = sns.color_palette("husl", 8)

    def plotar_distribuicao_alvo(self, y, titulo="Distribuição da Variável Alvo", salvar_caminho=None):

        contagem = pd.Series(y).value_counts()
        proporcao = pd.Series(y).value_counts(normalize=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Gráfico de barras
        bars = ax1.bar(['Sem Doença', 'Com Doença'], contagem.values,
                       color=self.paleta_cores[:2], alpha=0.8)
        ax1.set_title('Contagem Absoluta', fontsize=12)
        ax1.set_ylabel('Número de Amostras')

        # Adicionar valores nas barras
        for bar, valor in zip(bars, contagem.values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2., height + 0.1,
                     f'{valor:,}', ha='center', va='bottom')

        # Gráfico de pizza
        ax2.pie(proporcao.values, labels=['Sem Doença', 'Com Doença'],
                autopct='%1.1f%%', colors=self.paleta_cores[:2],
                startangle=90, explode=(0, 0.1))
        ax2.set_title('Proporção (%)', fontsize=12)

        plt.suptitle(titulo, fontsize=14, fontweight='bold')
        plt.tight_layout()

        if salvar_caminho:
            plt.savefig(salvar_caminho, dpi=300, bbox_inches='tight')
        plt.show()

    def plotar_correlacoes(self, dados, tamanho_figura=(12, 10), salvar_caminho=None):

        # Calcular matriz de correlação
        correlacao = dados.corr()

        plt.figure(figsize=tamanho_figura)
        mask = np.triu(np.ones_like(correlacao, dtype=bool))

        sns.heatmap(correlacao, mask=mask, annot=False, cmap='RdBu_r',
                    center=0, square=True, linewidths=.5,
                    cbar_kws={"shrink": .8})

        plt.title('Matriz de Correlação das Features', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if salvar_caminho:
            plt.savefig(salvar_caminho, dpi=300, bbox_inches='tight')
        plt.show()

        # Identificar correlações fortes
        correlacao_alvo = correlacao['DoençaCardíaca'].drop('DoençaCardíaca')
        correlacao_alvo = correlacao_alvo.sort_values(key=abs, ascending=False)

        print("\nCorrelações com a variável alvo (DoençaCardíaca):")
        print("=" * 50)
        for feature, corr in correlacao_alvo.head(10).items():
            print(f"{feature:25s}: {corr:+.3f}")

    def plotar_pca_clusters(self, X, labels, n_components=2, titulo="Visualização dos Clusters (PCA)", salvar_caminho=None):

        # Reduzir dimensionalidade com PCA
        pca = PCA(n_components=n_components, random_state=SEED)
        X_pca = pca.fit_transform(X)

        # Calcular variância explicada
        var_explicada = pca.explained_variance_ratio_

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Plot 2D
        if n_components >= 2:
            scatter = axes[0].scatter(X_pca[:, 0], X_pca[:, 1],
                                      c=labels, cmap='viridis',
                                      alpha=0.6, s=30)
            axes[0].set_xlabel(f'PC1 ({var_explicada[0] * 100:.1f}% var.)')
            axes[0].set_ylabel(f'PC2 ({var_explicada[1] * 100:.1f}% var.)')
            axes[0].set_title('Visualização 2D')
            plt.colorbar(scatter, ax=axes[0], label='Cluster')

        # Plot 3D se n_components >= 3
        if n_components >= 3:
            from mpl_toolkits.mplot3d import Axes3D
            ax3d = fig.add_subplot(122, projection='3d')
            scatter = ax3d.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2],
                                   c=labels, cmap='viridis', alpha=0.6, s=30)
            ax3d.set_xlabel(f'PC1 ({var_explicada[0] * 100:.1f}%)')
            ax3d.set_ylabel(f'PC2 ({var_explicada[1] * 100:.1f}%)')
            ax3d.set_zlabel(f'PC3 ({var_explicada[2] * 100:.1f}%)')
            ax3d.set_title('Visualização 3D')
            plt.colorbar(scatter, ax=ax3d, label='Cluster')
        else:
            # Plot de variância explicada cumulativa
            var_cumulativa = np.cumsum(var_explicada)
            axes[1].plot(range(1, len(var_cumulativa) + 1), var_cumulativa,
                         'bo-', linewidth=2)
            axes[1].set_xlabel('Número de Componentes Principais')
            axes[1].set_ylabel('Variância Explicada Cumulativa')
            axes[1].set_title('Variância Explicada por Componente')
            axes[1].grid(True, alpha=0.3)
            axes[1].set_xticks(range(1, len(var_cumulativa) + 1))
            axes[1].axhline(y=0.95, color='r', linestyle='--', alpha=0.7,
                            label='95% da variância')
            axes[1].legend()

        plt.suptitle(titulo, fontsize=14, fontweight='bold')
        plt.tight_layout()

        if salvar_caminho:
            plt.savefig(salvar_caminho, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"\nVariância explicada por componente:")
        for i, var in enumerate(var_explicada, 1):
            print(f"  PC{i}: {var * 100:.2f}%")
        print(f"  Total ({n_components} componentes): {sum(var_explicada) * 100:.2f}%")

    def plotar_tsne_clusters(self, X, labels, perplexidade=30, titulo="Visualização t-SNE dos Clusters", salvar_caminho=None):

        tsne = TSNE(n_components=2, perplexity=perplexidade,
                    random_state=SEED, n_iter=1000)
        X_tsne = tsne.fit_transform(X)

        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1],
                              c=labels, cmap='tab20', alpha=0.7, s=40)

        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.title(titulo, fontsize=14, fontweight='bold')
        plt.colorbar(scatter, label='Cluster')
        plt.grid(True, alpha=0.3)

        # Adicionar informação sobre número de clusters
        n_clusters = len(np.unique(labels))
        plt.text(0.02, 0.98, f'Número de clusters: {n_clusters}',
                 transform=plt.gca().transAxes, fontsize=10,
                 verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        if salvar_caminho:
            plt.savefig(salvar_caminho, dpi=300, bbox_inches='tight')
        plt.show()

    def plotar_distribuicao_features(self, dados, features, n_cols=3, salvar_caminho=None):

        #Plota distribuição de múltiplas features.
        n_features = len(features)
        n_rows = (n_features + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 4))
        axes = axes.flatten()

        for idx, feature in enumerate(features):
            if idx >= len(axes):
                break

            ax = axes[idx]

            if dados[feature].nunique() <= 10:  # Feature categórica
                contagem = dados[feature].value_counts().sort_index()
                bars = ax.bar(range(len(contagem)), contagem.values,
                              color=self.paleta_cores, alpha=0.8)
                ax.set_xticks(range(len(contagem)))
                ax.set_xticklabels(contagem.index, rotation=45)
                ax.set_ylabel('Contagem')

                # Adicionar valores nas barras
                for bar, valor in zip(bars, contagem.values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2., height + 0.1,
                            f'{valor:,}', ha='center', va='bottom', fontsize=8)
            else:  # Feature contínua
                ax.hist(dados[feature].dropna(), bins=30,
                        color=self.paleta_cores[0], alpha=0.7, edgecolor='black')
                ax.set_ylabel('Frequência')
                ax.axvline(dados[feature].mean(), color='red', linestyle='--',
                           linewidth=2, label=f'Média: {dados[feature].mean():.2f}')
                ax.legend()

            ax.set_title(feature, fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)

        # Ocultar eixos extras
        for idx in range(n_features, len(axes)):
            axes[idx].axis('off')

        plt.suptitle('Distribuição das Features', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if salvar_caminho:
            plt.savefig(salvar_caminho, dpi=300, bbox_inches='tight')
        plt.show()

    def plotar_boxplot_por_cluster(self, X, labels, feature_nomes, cluster_ids=None, salvar_caminho=None):
        if cluster_ids is None:
            cluster_ids = np.unique(labels)

        n_clusters = len(cluster_ids)

        # Selecionar algumas features importantes para visualização
        if len(feature_nomes) > 6:
            # Usar variância para selecionar features mais discriminativas
            variancias = np.var(X, axis=0)
            idx_importantes = np.argsort(variancias)[-6:][::-1]
            features_selecionadas = [feature_nomes[i] for i in idx_importantes]
            X_selecionado = X[:, idx_importantes]
        else:
            features_selecionadas = feature_nomes
            X_selecionado = X

        n_features = len(features_selecionadas)
        fig, axes = plt.subplots(n_features, 1, figsize=(12, n_features * 3))

        if n_features == 1:
            axes = [axes]

        for idx, (feature_nome, ax) in enumerate(zip(features_selecionadas, axes)):
            dados_plot = []
            nomes_clusters = []

            for cluster_id in cluster_ids:
                dados_cluster = X_selecionado[labels == cluster_id, idx]
                dados_plot.append(dados_cluster)
                nomes_clusters.append(f'Cluster {cluster_id}')

            bp = ax.boxplot(dados_plot, patch_artist=True, labels=nomes_clusters)

            # Colorir boxplots
            for patch, color in zip(bp['boxes'], self.paleta_cores[:n_clusters]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            ax.set_ylabel(feature_nome, fontsize=10)
            ax.set_title(f'Distribuição de {feature_nome} por Cluster', fontsize=11)
            ax.grid(True, alpha=0.3, axis='y')

        plt.suptitle('Comparação de Features por Cluster', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if salvar_caminho:
            plt.savefig(salvar_caminho, dpi=300, bbox_inches='tight')
        plt.show()