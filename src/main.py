import sys
import os
import torch
from src.dados.dataset_reservatorio import DatasetReservatorio
from src.modelos.pinn_completa import PINNCompleta
from src.treinamento.treinador import Treinador
from src.incerteza.bayesiano import IncertezaBayesiana
from src.visualizacao.visualizador import Visualizador


def main():
    print("=== Framework PINN para Reservatórios de Petróleo ===")
    print("Autor: Luiz Tiago Wilcke")
    print("Configurando ambiente...")
    
    # Garantir diretórios
    os.makedirs("checkpoints", exist_ok=True)
    
    # 1. Preparar Dados
    print("\n[1/4] Inicializando Carregadores de Dados (Sísmica + Poços)...")
    # O Dataset gerenciará a busca por arquivos reais ou mocks
    dataset = DatasetReservatorio(tamanho_epoch=50, seq_len=100)
    
    # 2. Instanciar Modelo
    print("\n[2/4] Construindo Arquitetura Multimodal (PINN + Transformers)...")
    modelo = PINNCompleta(dim_features=128)
    
    # 3. Treinamento
    # 3. Treinamento
    print("\n[3/4] Inicializando Loop de Treinamento (Física + Dados)...")
    
    if os.path.exists("checkpoints/modelo_final.pth"):
        modelo.load_state_dict(torch.load("checkpoints/modelo_final.pth"))
        print("Checkpoint carregado com sucesso. Continuando treinamento/ajuste fino...")
        # Pode continuar treinando ou apenas carregar
        treinador = Treinador(modelo, dataset, epocas=5, batch_size=4, learning_rate=1e-3)
    else:
        print("Checkpoint não encontrado! Iniciando treinamento do zero...")
        treinador = Treinador(modelo, dataset, epocas=5, batch_size=4, learning_rate=1e-3)
    
    # Executar treinamento (seja do zero ou fine-tuning)
    treinador.treinar()
    treinador.salvar_checkpoint("checkpoints/modelo_final.pth")
    
    # 4. Inferência e Incerteza
    print("\n[4/4] Realizando Inferência Bayesiana (MC Dropout)...")
    bayes = IncertezaBayesiana(modelo, num_amostras=20)
    
    # Pegar um exemplo para inferência
    sismica, poco, coords = dataset[0]
    # Adicionar dimensão de batch (1, ...)
    # sismica (D, H, W) -> (1, 1, D, H, W)
    sismica_input = sismica.unsqueeze(0).unsqueeze(0)
    poco_input = poco.unsqueeze(0) 
    coords_input = coords.unsqueeze(0)
    
    inputs = (sismica_input, poco_input, coords_input)
    
    # Predizer Pressão com Incerteza
    dist_p = bayes.predizer_distribuicao(inputs, campo_alvo='p')
    stats = bayes.calcular_estatisticas(dist_p)
    
    print(f"\nResultados da Inferência:")
    print(f"Pressão Média (Ponto Central): {stats['media'][0, 50, 0]:.4f}")
    print(f"Incerteza (Desvio Padrão): {stats['std'][0, 50, 0]:.4f}")
    print(f"Intervalo P10-P90: [{stats['p10'][0, 50, 0]:.4f}, {stats['p90'][0, 50, 0]:.4f}]")
    
    # 5. Visualização
    print("\n[5/5] Gerando Gráficos...")
    viz = Visualizador(output_dir="graficos")
    
    # Historico de Loss
    loss_hist = treinador.obter_historico_loss()
    viz.plotar_curva_loss(loss_hist)
    
    # Mapas 2D (Slices)
    # Usando o exemplo 'sismica' e 'poco'
    viz.plotar_fatias_2d(modelo, sismica, poco, z_fixo=0.5, t_fixo=0.5)
    
    # Mapas de Incerteza
    viz.plotar_incerteza_2d(bayes, sismica, poco, z_fixo=0.5, t_fixo=0.5)

    print("\n=== Execução Concluída com Sucesso! ===")

if __name__ == "__main__":
    main()
