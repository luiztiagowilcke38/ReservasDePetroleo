import torch
import torch.nn as nn

class EncoderPoco(nn.Module):
    """
    Encoder LSTM para processar sequências de perfis de poço (Profundidade, GR, RT, NPHI...).
    Entrada: Tensor (Batch, Seq_Len, N_Features)
    Saída: Vetor de features (Batch, Embedding_Dim)
    """
    def __init__(self, n_features=3, dim_oculta=64, dim_saida=128, num_camadas=2):
        super(EncoderPoco, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=dim_oculta,
            num_layers=num_camadas,
            batch_first=True,
            bidirectional=True
        )
        
        # Como é bidirecional, a dimensão oculta duplica
        self.fc = nn.Linear(dim_oculta * 2, dim_saida)

    def forward(self, x):
        # x shape: (B, L, F)
        saida_lstm, (h_n, c_n) = self.lstm(x)
        
        # Pegando o último estado oculto das duas direções
        # h_n shape: (num_layers*2, B, H)
        # Concatenamos os hidden states da última camada (frente e trás)
        ultimo_estado = torch.cat((h_n[-2,:,:], h_n[-1,:,:]), dim=1)
        
        x = self.fc(ultimo_estado)
        return x

if __name__ == "__main__":
    # Teste rápido
    modelo = EncoderPoco(n_features=3)
    entrada = torch.randn(4, 100, 3) # Batch 4, 100 pontos de profundidade, 3 curvas
    saida = modelo(entrada)
    print(f"Shape saida poço: {saida.shape}") # Esperado: (4, 128)
