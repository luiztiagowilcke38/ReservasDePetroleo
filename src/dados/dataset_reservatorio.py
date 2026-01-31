import torch
from torch.utils.data import Dataset
import numpy as np
from src.dados.carregador_sismica import CarregadorSismica
from src.dados.carregador_poco import CarregadorPoco

class DatasetReservatorio(Dataset):
    """
    Dataset PyTorch para o Framework PINN.
    Fornece pares de (Sismica, Sequencia_Poco) e Pontos de Colocação para Física.
    """
    def __init__(self, tamanho_epoch=1000, seq_len=100):
        """
        tamanho_epoch: Número de iterações por época (como geramos pontos aleatórios, é virtual).
        seq_len: Tamanho da sequência de perfis de poço a ser mostrada (LSTM).
        """
        self.tamanho_epoch = tamanho_epoch
        self.seq_len = seq_len
        
        # Carregar Dados
        self.loader_sismica = CarregadorSismica()
        self.tensor_sismica = self.loader_sismica.obter_tensor_pytorch() # (1, D, H, W) -> add Batch depois
        
        self.loader_poco = CarregadorPoco()
        self.df_poco = self.loader_poco.pre_processar()
        
        # Converter Poço para Tensor
        cols_poco = ['GR', 'RT', 'NPHI']
        self.dados_poco = torch.tensor(self.df_poco[cols_poco].values).float() # (Total_Depth, Feat)
        
        print(f"Dataset Inicializado. Sismica: {self.tensor_sismica.shape}, Poco: {self.dados_poco.shape}")

    def __len__(self):
        return self.tamanho_epoch

    def __getitem__(self, idx):
        """
        Retorna:
        - sismica: O cubo sísmico (ou crop). Aqui retornamos o cubo todo (1, D, H, W).
        - poco_seq: Um trecho aleatório ou fixo do perfil do poço (Seq_Len, Features).
        - coords_colocacao: Pontos (x, y, z, t) aleatórios para avaliar a física.
        """
        # 1. Sismica
        # Removemos a dimensão de batch extra se existir, pois o DataLoader adiciona
        sismica = self.tensor_sismica.squeeze(0) 
        
        # 2. Sequência de Poço (Amostragem Aleatória de um trecho)
        max_idx = len(self.dados_poco) - self.seq_len
        if max_idx > 0:
            start_idx = np.random.randint(0, max_idx)
            poco_seq = self.dados_poco[start_idx : start_idx + self.seq_len]
        else:
            # Se poço for curto, faz padding
            padding = torch.zeros(self.seq_len - len(self.dados_poco), 3)
            poco_seq = torch.cat([self.dados_poco, padding], dim=0)
            
        # 3. Pontos de Colocação (Physics Loss)
        # Gerar N pontos aleatórios no domínio (x, y, z, t)
        # Normalizados entre 0 e 1
        num_pontos = 1000
        coords_colocacao = torch.rand(num_pontos, 4) # (x, y, z, t)
        
        return sismica, poco_seq, coords_colocacao

if __name__ == "__main__":
    ds = DatasetReservatorio(tamanho_epoch=5)
    sis, poc, coord = ds[0]
    print(f"Item Shape - Sis: {sis.shape}, Poc: {poc.shape}, Coord: {coord.shape}")
