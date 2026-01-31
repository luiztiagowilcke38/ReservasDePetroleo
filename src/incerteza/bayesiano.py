import torch
import numpy as np

class IncertezaBayesiana:
    """
    Gerencia a Quantificação de Incerteza usando Monte Carlo (MC) Dropout.
    """
    def __init__(self, modelo, num_amostras=50):
        self.modelo = modelo
        self.num_amostras = num_amostras

    def ativar_dropout(self):
        """
        Força o modelo a manter o Dropout ativo durante a inferência (eval mode).
        """
        for m in self.modelo.modules():
            if m.__class__.__name__.startswith('Dropout'):
                m.train()

    def predizer_distribuicao(self, inputs, campo_alvo='p'):
        """
        Realiza múltiplas passagens forward para gerar uma distribuição de predições.
        inputs: tupla (sismica, pocos, coords)
        campo_alvo: chave da saída para analisar ('p', 'sw', 'k', 'phi')
        """
        self.modelo.eval()
        self.ativar_dropout()
        
        predicoes = []
        sismica, pocos, coords = inputs
        
        with torch.no_grad():
            for _ in range(self.num_amostras):
                saida = self.modelo(sismica, pocos, coords)
                val = saida[campo_alvo].cpu().numpy()
                predicoes.append(val)
        
        # Shape: (Num_Amostras, Batch, Pontos, 1)
        return np.array(predicoes)

    def calcular_estatisticas(self, distribuicao):
        """
        Calcula média, desvio padrão e percentis (P10, P50, P90).
        """
        media = np.mean(distribuicao, axis=0)
        desvio = np.std(distribuicao, axis=0)
        
        p10 = np.percentile(distribuicao, 10, axis=0)
        p50 = np.percentile(distribuicao, 50, axis=0)
        p90 = np.percentile(distribuicao, 90, axis=0)
        
        return {
            'media': media,
            'std': desvio,
            'p10': p10,
            'p50': p50,
            'p90': p90
        }

    def estimar_stooip_probabilistico(self, phi_dist, sw_dist, volume_bulk, bo_fator=1.2):
        """
        Calcula a distribuição do STOOIP.
        STOOIP = (V * phi * (1-Sw)) / Bo
        """
        # phi_dist e sw_dist são arrays de shape (Num_Amostras, ...)
        
        stooip_samples = (volume_bulk * phi_dist * (1 - sw_dist)) / bo_fator
        
        # Somar sobre todo o volume do reservatório (assumindo que as entradas cobrem o grid)
        # Se os inputs forem pontos, stooip_samples será por ponto.
        # Para volume total, precisaríamos integrar.
        # Aqui retornamos a estatística por ponto ou total dependendo da entrada.
        
        return self.calcular_estatisticas(stooip_samples)
