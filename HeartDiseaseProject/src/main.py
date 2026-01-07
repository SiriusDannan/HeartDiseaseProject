#Script principal - Orquestra todo o pipeline de predição de doença cardíaca.

import sys
import os
import time
from datetime import datetime

# Adicionar diretório src ao path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import *
from src.preprocessamento import Preprocessador
from src.treinamento_kmeans import KMeansCardiaco
from src.validacao import ValidacaoModelo
from src.metricas import MetricasAvaliacao
from src.visualizacao import VisualizacaoDados
from src.otimizacao import OtimizadorKMeans


def main():
    """
    Função principal que executa todo o pipeline.
    """
    print("\n" + "=" * 70)
    print("SISTEMA DE PREDIÇÃO DE DOENÇA CARDÍACA - K-MEANS")
    print("=" * 70)
    print(f"Data e Hora: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    print(f"Diretório de Trabalho: {BASE_DIR}")
    print("=" * 70)

    # Registrar tempo inicial
    tempo_inicio = time.time()

    try:
        # ====================================================================
        # 1. CARREGAMENTO E PRÉ-PROCESSAMENTO DOS DADOS
        # ====================================================================
        print("\n[ETAPA 1/5] CARREGAMENTO E PRÉ-PROCESSAMENTO")
        print("-" * 50)

        # Inicializar preprocessador
        preprocessador = Preprocessador(metodo_normalizacao='z-score')

        # Carregar dados de treino
        dados_treino = preprocessador.carregar_dados_treino()

        # Analisar distribuições
        preprocessador.analisar_distribuicoes(dados_treino)

        # Preparar dados para treinamento (divisão 70/30)
        X_treino, X_teste, y_treino, y_teste = preprocessador.preparar_dados_treino(
            dados_treino, test_size=TEST_SIZE, seed=SEED
        )

        # Carregar dados de validação (1000 exemplos)
        dados_validacao = preprocessador.carregar_dados_validacao()
        X_validacao, y_validacao = preprocessador.preparar_dados_validacao(dados_validacao)

        # ====================================================================
        # 2. VISUALIZAÇÃO INICIAL DOS DADOS
        # ====================================================================
        print("\n[ETAPA 2/5] VISUALIZAÇÃO INICIAL DOS DADOS")
        print("-" * 50)

        visualizador = VisualizacaoDados()

        # Plotar distribuição da variável alvo
        visualizador.plotar_distribuicao_alvo(
            dados_treino['DoençaCardíaca'],
            titulo="Distribuição de Doença Cardíaca no Dataset de Treino",
            salvar_caminho=RESULTS_DIR / "distribuicao_alvo.png"
        )

        # Plotar distribuição de algumas features importantes
        features_para_visualizar = ['PressaoAlta', 'ColesterolAlto', 'IMC', 'Idade', 'SaudeGeral']
        visualizador.plotar_distribuicao_features(
            dados_treino,
            features_para_visualizar,
            salvar_caminho=RESULTS_DIR / "distribuicao_features.png"
        )

        # ====================================================================
        # 3. OTIMIZAÇÃO DE HIPERPARÂMETROS
        # ====================================================================
        print("\n[ETAPA 3/5] OTIMIZAÇÃO DE HIPERPARÂMETROS")
        print("-" * 50)

        otimizador = OtimizadorKMeans(X_treino, y_treino)

        # Encontrar melhor número de clusters usando silhouette
        resultado_otimizacao_k = otimizador.encontrar_melhor_k_silhouette(k_range=range(2, 8))
        melhor_k = resultado_otimizacao_k['melhor_k']

        # Análise de sensibilidade
        df_sensibilidade = otimizador.analisar_sensibilidade_parametros()

        # ====================================================================
        # 4. TREINAMENTO DO MODELO K-MEANS
        # ====================================================================
        print("\n[ETAPA 4/5] TREINAMENTO DO MODELO")
        print("-" * 50)

        # Inicializar e treinar modelo com melhor k encontrado
        modelo_kmeans = KMeansCardiaco(n_clusters=melhor_k, random_state=SEED)
        modelo_kmeans.treinar(X_treino, y_treino)

        # Analisar clusters
        nomes_features = [col for col in X_treino.columns]
        modelo_kmeans.analisar_clusters(X_treino, y_treino, nomes_features)

        # Visualizar clusters
        visualizador.plotar_pca_clusters(
            X_treino.values,
            modelo_kmeans.labels_treino,
            titulo=f"Visualização dos {melhor_k} Clusters (PCA)",
            salvar_caminho=RESULTS_DIR / "pca_clusters.png"
        )

        visualizador.plotar_tsne_clusters(
            X_treino.values,
            modelo_kmeans.labels_treino,
            titulo=f"Visualização dos {melhor_k} Clusters (t-SNE)",
            salvar_caminho=RESULTS_DIR / "tsne_clusters.png"
        )

        # ====================================================================
        # 5. AVALIAÇÃO E VALIDAÇÃO DO MODELO
        # ====================================================================
        print("\n[ETAPA 5/5] AVALIAÇÃO E VALIDAÇÃO")
        print("-" * 50)

        # Inicializar validador e avaliador
        validador = ValidacaoModelo(modelo_kmeans)
        metricas_avaliacao = MetricasAvaliacao(modelo_kmeans)

        # 5.1 Validação no conjunto de teste
        print("\n[5.1] VALIDAÇÃO NO CONJUNTO DE TESTE (30% dos dados)")

        # Fazer predições com probabilidades
        predicoes_teste, prob_teste = modelo_kmeans.prever_com_probabilidades(X_teste)

        # Calcular métricas completas
        metricas_teste = metricas_avaliacao.calcular_metricas_completas(
            y_teste, predicoes_teste, prob_teste
        )

        # Gerar visualizações
        metricas_avaliacao.plotar_matriz_confusao(
            salvar_caminho=RESULTS_DIR / "matriz_confusao_teste.png"
        )

        metricas_avaliacao.plotar_curva_roc(
            salvar_caminho=RESULTS_DIR / "curva_roc_teste.png"
        )

        # Calcular importância das features
        df_importancia = metricas_avaliacao.calcular_importancia_features(
            X_treino.values, nomes_features
        )

        if df_importancia is not None:
            metricas_avaliacao.plotar_importancia_features(
                df_importancia,
                top_n=15,
                salvar_caminho=RESULTS_DIR / "importancia_features.png"
            )

        # Salvar métricas detalhadas
        metricas_avaliacao.salvar_metricas(
            caminho=RESULTS_DIR / "metricas_detalhadas.txt"
        )

        # 5.2 Predição no conjunto de validação (1000 exemplos)
        print("\n[5.2] PREDIÇÃO NO CONJUNTO DE VALIDAÇÃO (1000 exemplos)")

        predicoes_validacao, prob_validacao = validador.predizer_validacao(
            X_validacao,
            salvar_caminho=RESULTS_DIR / "predicoes_validacao.csv"
        )

        # Se tivermos labels verdadeiras para validação, calcular métricas
        if y_validacao is not None:
            print("\nAvaliando predições de validação (se labels disponíveis):")
            metricas_validacao = metricas_avaliacao.calcular_metricas_completas(
                y_validacao, predicoes_validacao, prob_validacao
            )

        # 5.3 Análise de erros
        print("\n[5.3] ANÁLISE DETALHADA DE ERROS")
        validador.analisar_erros(X_teste, y_teste)

        # ====================================================================
        # 6. SALVAMENTO DO MODELO E RESULTADOS FINAIS
        # ====================================================================
        print("\n" + "=" * 70)
        print("SALVAMENTO FINAL DE RESULTADOS")
        print("=" * 70)

        # Salvar modelo treinado
        modelo_kmeans.salvar_modelo()

        # Salvar resumo executivo
        salvar_resumo_executivo(modelo_kmeans, metricas_teste, melhor_k)

        # Calcular tempo total de execução
        tempo_total = time.time() - tempo_inicio
        minutos = int(tempo_total // 60)
        segundos = tempo_total % 60

        print("\n" + "=" * 70)
        print("PIPELINE CONCLUÍDO COM SUCESSO!")
        print("=" * 70)
        print(f"Tempo total de execução: {minutos} min {segundos:.1f} seg")
        print(f"Modelo treinado com {melhor_k} clusters")
        print(f"Acurácia no teste: {metricas_teste['acuracia']:.4f}")
        print(f"F1-Score no teste: {metricas_teste['f1_score']:.4f}")
        print(f"AUC-ROC no teste: {metricas_teste['auc_roc']:.4f}")
        print("\nArquivos gerados na pasta 'resultados/':")

        # Listar arquivos gerados
        for arquivo in RESULTS_DIR.glob("*"):
            if arquivo.is_file():
                print(f"  - {arquivo.name}")

        print("\n" + "=" * 70)

    except Exception as e:
        print(f"\nERRO DURANTE A EXECUÇÃO: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


def salvar_resumo_executivo(modelo_kmeans, metricas, melhor_k):
    """Parâmetros:
    -----------
    modelo_kmeans : KMeansCardiaco
        Modelo treinado
    metricas : dict
        Métricas de avaliação
    melhor_k : int
        Melhor número de clusters
    """
    caminho_resumo = RESULTS_DIR / "resumo_executivo.txt"

    with open(caminho_resumo, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("RESUMO EXECUTIVO - MODELO K-MEANS PARA DOENÇA CARDÍACA\n")
        f.write("=" * 70 + "\n\n")

        f.write("📊 RESULTADOS PRINCIPAIS\n")
        f.write("-" * 40 + "\n")
        f.write(f"• Número ótimo de clusters: {melhor_k}\n")
        f.write(f"• Acurácia: {metricas['acuracia']:.4f}\n")
        f.write(f"• F1-Score: {metricas['f1_score']:.4f}\n")
        f.write(f"• Sensibilidade: {metricas['sensibilidade']:.4f}\n")
        f.write(f"• Especificidade: {metricas['especificidade']:.4f}\n")
        f.write(f"• AUC-ROC: {metricas['auc_roc']:.4f}\n\n")

        f.write("MAPEAMENTO DE CLUSTERS\n")
        f.write("-" * 40 + "\n")
        for cluster_id, classe in modelo_kmeans.mapeamento_clusters.items():
            f.write(f"• Cluster {cluster_id} → {'Com Doença' if classe == 1 else 'Sem Doença'}\n")
        f.write("\n")

        f.write("INTERPRETAÇÃO CLÍNICA\n")
        f.write("-" * 40 + "\n")
        f.write("1. Sensibilidade alta: Bom para identificar pacientes doentes\n")
        f.write("2. Especificidade alta: Bom para evitar falsos alarmes\n")
        f.write("3. AUC-ROC > 0.7: Modelo com boa capacidade discriminatória\n")
        f.write("4. F1-Score balanceado: Equilíbrio entre precisão e recall\n\n")

        f.write("RECOMENDAÇÕES\n")
        f.write("-" * 40 + "\n")
        f.write("• O modelo pode ser usado para triagem inicial\n")
        f.write("• Pacientes classificados como de alto risco devem ser avaliados clinicamente\n")
        f.write("• Considerar fatores clínicos adicionais para decisão final\n")
        f.write("• Monitorar desempenho com novos dados periodicamente\n")

    print(f"Resumo executivo salvo em: {caminho_resumo}")

if __name__ == "__main__":
    # Executar pipeline completo
    sys.exit(main())