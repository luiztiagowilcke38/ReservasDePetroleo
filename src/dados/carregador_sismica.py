import numpy as np
import segyio
import torch
import os

class CarregadorSismica:
    """
    Classe para carregar e processar dados sísmicos 3D (formato SEGY).
    """
    def __init__(self, caminho_arquivo=None):
        self.caminho_arquivo = caminho_arquivo
        self.dados = None
        self.info_cabecalho = {}

    def carregar_dados(self):
        """
        Carrega o cubo sísmico. Se o arquivo não existir, gera dados sintéticos (mock).
        """
        if self.caminho_arquivo and os.path.exists(self.caminho_arquivo):
            try:
                with segyio.open(self.caminho_arquivo, ignore_geometry=True) as f:
                    # Carregando traços sísmicos para memória
                    self.dados = segyio.tools.cube(f)
                    self.info_cabecalho['n_tracos'] = f.tracecount
                    self.info_cabecalho['n_amostras'] = f.samples.size
                    print(f"Dados sísmicos carregados de {self.caminho_arquivo}")
            except Exception as e:
                print(f"Erro ao ler arquivo SEGY: {e}. Gerando mock.")
                self.gerar_mock()
        else:
            print("Arquivo não encontrado ou não especificado. Gerando dados sísmicos sintéticos (Mock).")
            self.gerar_mock()
        
        return self.dados

    def gerar_mock(self, dimensoes=(50, 50, 100)):
        """
        Gera um cubo sísmico sintético com ruído gaussiano e algumas estruturas.
        """
        # Simulando camadas geológicas com funções trigonométricas
        x = np.linspace(0, 10, dimensoes[0])
        y = np.linspace(0, 10, dimensoes[1])
        z = np.linspace(0, 5, dimensoes[2])
        
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # Estrutura básica: camadas dobradas
        sinal = np.sin(X + Y) * np.exp(-0.1 * Z)
        
        # Adicionando ruído
        ruido = np.random.normal(0, 0.1, dimensoes)
        self.dados = sinal + ruido
        
        self.info_cabecalho['mock'] = True
        self.info_cabecalho['dimensoes'] = dimensoes
        print(f"Mock sísmico gerado com dimensões {dimensoes}")

    def obter_tensor_pytorch(self):
        """
        Retorna os dados convertidos para tensor PyTorch.
        """
        if self.dados is None:
            self.carregar_dados()
        
        # Normalização Z-score
        media = np.mean(self.dados)
        desvio = np.std(self.dados)
        dados_norm = (self.dados - media) / (desvio + 1e-8)
        
        # Convertendo para float32 e adicionando dimensão de canal (C, D, H, W)
        tensor = torch.from_numpy(dados_norm).float()
        return tensor.unsqueeze(0) # Adiciona canal

if __name__ == "__main__":
    loader = CarregadorSismica()
    cubo = loader.carregar_dados()
    tensor = loader.obter_tensor_pytorch()
    print(f"Formato do Tensor: {tensor.shape}")
