#Módulo para cálculo de métricas.

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
f1_score, roc_auc_score, confusion_matrix, roc_curve, auc, classification_report)
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import *

class MetricasAvaliacao:
    """Classe para cálculo e visualização de métricas."""

    def __init__(self, modelo_kmeans):
        self.modelo = modelo_kmeans
        self.metricas = {}
        self.curva_roc = None

    def calcular_metricas_completas(self, y_verdadeiro, y_predito, probabilidades=None):

        #Calcula todas as métricas de avaliação.
        print(f"\n{'=' * 60}")
        print("CÁLCULO DE MÉTRICAS COMPLETAS")
        print('=' * 60)

        # Métricas básicas
        acuracia = accuracy_score(y_verdadeiro, y_predito)
        precisao = precision_score(y_verdadeiro, y_predito, zero_division=0)
        sensibilidade = recall_score(y_verdadeiro, y_predito, zero_division=0)
        f1 = f1_score(y_verdadeiro, y_predito, zero_division=0)

        # Matriz de confusão
        matriz = confusion_matrix(y_verdadeiro, y_predito)

        # Métricas derivadas da matriz de confusão
        if matriz.shape == (2, 2):
            tn, fp, fn, tp = matriz.ravel()
            especificidade = tn / (tn + fp) if (tn + fp) > 0 else 0
            vpp = tp / (tp + fp) if (tp + fp) > 0 else 0  # Valor Preditivo Positivo
            vpn = tn / (tn + fn) if (tn + fn) > 0 else 0  # Valor Preditivo Negativo
        else:
            especificidade = vpp = vpn = 0

        # AUC-ROC se probabilidades disponíveis
        auc_roc = 0
        if probabilidades is not None:
            try:
                auc_roc = roc_auc_score(y_verdadeiro, probabilidades)
                # Calcular curva ROC completa
                fpr, tpr, thresholds = roc_curve(y_verdadeiro, probabilidades)
                self.curva_roc = {'fpr': fpr, 'tpr': tpr, 'thresholds': thresholds}
            except:
                auc_roc = 0

        # Compilar todas as métricas
        self.metricas = {
            'acuracia': acuracia,
            'precisao': precisao,
            'sensibilidade': sensibilidade,
            'especificidade': especificidade,
            'f1_score': f1,
            'auc_roc': auc_roc,
            'vpp': vpp,
            'vpn': vpn,
            'matriz_confusao': matriz
        }

        # Exibir métricas
        print(f"\nMétricas de Avaliação:")
        print(f"  Acurácia: {acuracia:.4f}")
        print(f"  Precisão: {precisao:.4f}")
        print(f"  Sensibilidade (Recall): {sensibilidade:.4f}")
        print(f"  Especificidade: {especificidade:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  AUC-ROC: {auc_roc:.4f}")
        print(f"  VPP: {vpp:.4f}")
        print(f"  VPN: {vpn:.4f}")

        return self.metricas

    def plotar_matriz_confusao(self, salvar_caminho=None):

        #Plota matriz de confusão.
        if 'matriz_confusao' not in self.metricas:
            print("Execute calcular_metricas_completas() primeiro")
            return

        matriz = self.metricas['matriz_confusao']

        plt.figure(figsize=(8, 6))
        sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues',
                    cbar=True, square=True,
                    xticklabels=['Sem Doença', 'Com Doença'],
                    yticklabels=['Sem Doença', 'Com Doença'])

        plt.title('Matriz de Confusão - Modelo K-means', fontsize=14, fontweight='bold')
        plt.ylabel('Verdadeiro', fontsize=12)
        plt.xlabel('Predito', fontsize=12)
        plt.tight_layout()

        if salvar_caminho is None:
            salvar_caminho = RESULTS_DIR / "matriz_confusao.png"

        plt.savefig(salvar_caminho, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Matriz de confusão salva em: {salvar_caminho}")

    def plotar_curva_roc(self, salvar_caminho=None):

        #Plota curva ROC.
        if self.curva_roc is None:
            print("Curva ROC não disponível. Forneça probabilidades ao calcular métricas.")
            return

        fpr = self.curva_roc['fpr']
        tpr = self.curva_roc['tpr']
        auc_score = self.metricas.get('auc_roc', 0)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                 label=f'Curva ROC (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Aleatório')

        # Encontrar ponto ótimo (mais próximo do canto superior esquerdo)
        distancias = np.sqrt(fpr ** 2 + (1 - tpr) ** 2)
        idx_otimo = np.argmin(distancias)
        plt.plot(fpr[idx_otimo], tpr[idx_otimo], 'ro', markersize=10,
                 label=f'Ponto Ótimo\nFPR={fpr[idx_otimo]:.3f}, TPR={tpr[idx_otimo]:.3f}')

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Taxa de Falsos Positivos', fontsize=12)
        plt.ylabel('Taxa de Verdadeiros Positivos', fontsize=12)
        plt.title('Curva ROC - Modelo K-means', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)

        if salvar_caminho is None:
            salvar_caminho = RESULTS_DIR / "curva_roc.png"

        plt.savefig(salvar_caminho, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Curva ROC salva em: {salvar_caminho}")

    def calcular_importancia_features(self, X_treino, nomes_features):
        
        #Calcula importância das features baseada na variância intra-cluster.
        print(f"\n{'=' * 60}")
        print("CÁLCULO DE IMPORTÂNCIA DAS FEATURES")
        print('=' * 60)

        if self.modelo.modelo is None:
            print("Modelo não treinado")
            return None

        labels = self.modelo.labels_treino
        n_clusters = self.modelo.n_clusters

        # Calcular variância total por feature
        variancia_total = np.var(X_treino, axis=0)

        # Calcular variância intra-cluster
        variancia_intra = np.zeros(X_treino.shape[1])

        for cluster_id in range(n_clusters):
            indices_cluster = np.where(labels == cluster_id)[0]
            if len(indices_cluster) > 1:
                pontos_cluster = X_treino[indices_cluster]
                variancia_intra += np.var(pontos_cluster, axis=0) * len(indices_cluster)

        # Normalizar pelo número total de pontos
        variancia_intra = variancia_intra / len(X_treino)

        # Calcular redução percentual na variância
        reducao_variancia = 1 - (variancia_intra / (variancia_total + 1e-10))

        # Criar DataFrame com resultados
        df_importancia = pd.DataFrame({
            'Feature': nomes_features[:len(reducao_variancia)],
            'Variancia_Total': variancia_total,
            'Variancia_Intra_Cluster': variancia_intra,
            'Reducao_Variancia': reducao_variancia,
            'Importancia_Relativa': reducao_variancia / reducao_variancia.sum()
        })

        # Ordenar por importância
        df_importancia = df_importancia.sort_values('Importancia_Relativa', ascending=False)

        print("\nTop 10 Features Mais Importantes:")
        print(df_importancia.head(10).to_string(index=False))

        return df_importancia

    def plotar_importancia_features(self, df_importancia, top_n=15, salvar_caminho=None):

        if df_importancia is None:
            print("DataFrame de importância não disponível")
            return

        # Selecionar top N features
        df_top = df_importancia.head(top_n).copy()
        df_top = df_top.sort_values('Importancia_Relativa', ascending=True)

        plt.figure(figsize=(10, 8))
        bars = plt.barh(df_top['Feature'], df_top['Importancia_Relativa'],
                        color='steelblue', alpha=0.8)

        # Adicionar valores nas barras
        for bar in bars:
            width = bar.get_width()
            plt.text(width + 0.001, bar.get_y() + bar.get_height() / 2,
                     f'{width:.3f}', ha='left', va='center', fontsize=9)

        plt.xlabel('Importância Relativa', fontsize=12)
        plt.title(f'Top {top_n} Features Mais Importantes\n(Baseado na Redução da Variância Intra-Cluster)',
                  fontsize=14, fontweight='bold')
        plt.grid(True, axis='x', alpha=0.3)
        plt.tight_layout()

        if salvar_caminho is None:
            salvar_caminho = RESULTS_DIR / "importancia_features.png"

        plt.savefig(salvar_caminho, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Importância das features salva em: {salvar_caminho}")

    def salvar_metricas(self, caminho=None):

        if not self.metricas:
            print("Nenhuma métrica calculada")
            return

        if caminho is None:
            caminho = RESULTS_DIR / "metricas_detalhadas.txt"

        with open(caminho, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("MÉTRICAS DO MODELO K-MEANS PARA DOENÇA CARDÍACA\n")
            f.write("=" * 60 + "\n\n")

            f.write("PARÂMETROS DO MODELO:\n")
            f.write(f"Número de clusters: {self.modelo.n_clusters}\n")
            f.write(f"Semente aleatória: {self.modelo.random_state}\n")
            f.write(f"Inércia: {self.modelo.inercia:.2f}\n\n")

            f.write("MAPEAMENTO DE CLUSTERS:\n")
            for cluster_id, classe in self.modelo.mapeamento_clusters.items():
                f.write(f"  Cluster {cluster_id} → Classe {classe}\n")
            f.write("\n")

            f.write("MÉTRICAS DE DESEMPENHO:\n")
            f.write("=" * 40 + "\n")

            for nome, valor in self.metricas.items():
                if nome != 'matriz_confusao':
                    f.write(f"{nome.capitalize().replace('_', ' ')}: {valor:.4f}\n")

            f.write("\nMATRIZ DE CONFUSÃO:\n")
            matriz = self.metricas['matriz_confusao']
            if matriz.shape == (2, 2):
                f.write(f"                 Predito\n")
                f.write(f"              0       1\n")
                f.write(f"Verdadeiro 0  {matriz[0, 0]:4d}    {matriz[0, 1]:4d}\n")
                f.write(f"           1  {matriz[1, 0]:4d}    {matriz[1, 1]:4d}\n")

            f.write("\n" + "=" * 60 + "\n")
            f.write("INTERPRETAÇÃO CLÍNICA DAS MÉTRICAS:\n")
            f.write("=" * 60 + "\n")
            f.write("1. Sensibilidade (Recall): Capacidade de identificar corretamente pacientes com doença\n")
            f.write("2. Especificidade: Capacidade de identificar corretamente pacientes sem doença\n")
            f.write("3. VPP (Valor Preditivo Positivo): Probabilidade de ter doença quando o teste é positivo\n")
            f.write("4. VPN (Valor Preditivo Negativo): Probabilidade de não ter doença quando o teste é negativo\n")
            f.write("5. AUC-ROC: Capacidade geral de discriminação entre doentes e não-doentes\n")

        print(f"Métricas detalhadas salvas em: {caminho}")