import torch
import torch.nn as nn
import torch.nn.functional as F

class MecanismoAtencao(nn.Module):
    """
    Mecanismo de Atenção (Cross-Attention) para fundir features de Sísmica e Poço.
    Query: Dados de Sísmica (Contexto global/regional)
    Key/Value: Dados de Poço (Informação local precisa)
    """
    def __init__(self, dim_modelo=128, num_cabecas=4):
        super(MecanismoAtencao, self).__init__()
        
        self.multihead_attn = nn.MultiheadAttention(embed_dim=dim_modelo, num_heads=num_cabecas, batch_first=True)
        self.norma = nn.LayerNorm(dim_modelo)

    def forward(self, sismica, pocos):
        """
        sismica: (Batch, 1, Dim) - Tratado como Query
        pocos: (Batch, N_Pocos, Dim) - Tratado como Key e Value
        """
        # Se sismica vier como (B, Dim), adicionamos dimensão de sequência (B, 1, Dim)
        if sismica.dim() == 2:
            sismica = sismica.unsqueeze(1)
            
        # Atenção
        attn_output, _ = self.multihead_attn(query=sismica, key=pocos, value=pocos)
        
        # Conexão residual e normalização
        saida = self.norma(sismica + attn_output)
        
        return saida.squeeze(1) # Retorna (B, Dim)

if __name__ == "__main__":
    attn = MecanismoAtencao()
    feat_sismica = torch.randn(2, 128)
    feat_pocos = torch.randn(2, 5, 128) # 5 poços por amostra no batch
    
    saida = attn(feat_sismica, feat_pocos)
    print(f"Shape saida atenção: {saida.shape}")
