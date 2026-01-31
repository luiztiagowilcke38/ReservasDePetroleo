import torch
import torch.nn as nn
from src.modelos.encoder_sismico import EncoderSismico
from src.modelos.encoder_poco import EncoderPoco
from src.modelos.atencao import MecanismoAtencao

class PINNCompleta(nn.Module):
    """
    Arquitetura Multimodal PINN para Reservatórios.
    Integra Sísmica (CNN3D) + Poços (LSTM) + Atenção -> Física (Darcy).
    """
    def __init__(self, dim_features=128):
        super(PINNCompleta, self).__init__()
        
        # Encoders
        self.encoder_sismica = EncoderSismico(dim_saida=dim_features)
        self.encoder_poco = EncoderPoco(dim_saida=dim_features)
        self.atencao = MecanismoAtencao(dim_modelo=dim_features)
        
        # Redes Neurais Densas (MLPs) para predizer os campos físicos
        # Entrada: (x, y, z, t) + Features Multimodais
        # dim_input_mlp = 4 (coords) + dim_features (contexto)
        self.dim_mlp_input = 4 + dim_features
        
        # Decoder para Pressão (p) e Saturação (Sw)
        self.head_dinamico = nn.Sequential(
            nn.Linear(self.dim_mlp_input, 64),
            nn.Tanh(),
            nn.Dropout(0.1), # Para MC Dropout
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(64, 2) # Saída: p, Sw
        )
        
        # Decoder para Propriedades Estáticas (Permeabilidade K, Porosidade phi)
        # K e Phi dependem principalmente da rocha (posição), menos do tempo
        self.head_estatico = nn.Sequential(
            nn.Linear(3 + dim_features, 64), # Apenas (x,y,z) + features
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(64, 2) # Saída: K, phi
        )

    def forward(self, x_sismica, x_pocos_seq, coordenadas_espaco_tempo):
        """
        x_sismica: (B, 1, D, H, W)
        x_pocos_seq: (B, Seq, Feat)
        coordenadas_espaco_tempo: (B, Pontos, 4) -> (x, y, z, t) para avaliar a física
        """
        # 1. Extração de Features
        feat_sismica = self.encoder_sismica(x_sismica) # (B, Dim)
        feat_poco = self.encoder_poco(x_pocos_seq) # (B, Dim)
        
        # 2. Fusão Multimodal (Atualmente simples, pode expandir para Cross-Attention complexa)
        # Aqui, estamos tratando feat_poco como uma única feature agregada.
        # Para atenção mais rica, o encoder de poço deveria retornar sequência.
        # Simplificação: Usar atenção entre a sismica e o poço agregado.
        
        # Expandindo para usar atenção (Query=Sismica, Key/Val=Poco)
        # Como ambos são vetores 1D (Batch, Dim), a atenção é simples.
        contexto = self.atencao(feat_sismica, feat_poco.unsqueeze(1))
        
        # 3. Predição nos Pontos de Colocação (PINN)
        # coordenadas: (B, N_Pontos, 4)
        B, N, _ = coordenadas_espaco_tempo.shape
        
        # Replicar contexto para todos os pontos
        contexto_expandido = contexto.unsqueeze(1).expand(B, N, -1) # (B, N, Dim)
        
        # Concatenação: Coords + Contexto
        input_mlp = torch.cat([coordenadas_espaco_tempo, contexto_expandido], dim=2)
        
        # Predição Dinâmica
        out_dinamico = self.head_dinamico(input_mlp)
        p = out_dinamico[:, :, 0:1] # Pressão
        sw = torch.sigmoid(out_dinamico[:, :, 1:2]) # Saturação (0-1)
        
        # Predição Estática (usa apenas x,y,z)
        coords_espaciais = coordenadas_espaco_tempo[:, :, :3]
        input_estatico = torch.cat([coords_espaciais, contexto_expandido], dim=2)
        
        out_estatico = self.head_estatico(input_estatico)
        k = torch.exp(out_estatico[:, :, 0:1]) # K positivo (exp)
        phi = torch.sigmoid(out_estatico[:, :, 1:2]) # Porosidade (0-1)
        
        return {
            'p': p,
            'sw': sw,
            'k': k,
            'phi': phi
        }

if __name__ == "__main__":
    modelo = PINNCompleta()
    # Mock inputs
    sis = torch.randn(2, 1, 32, 32, 32)
    poc = torch.randn(2, 50, 3)
    coords = torch.randn(2, 100, 4) # 100 pontos de colocação
    
    out = modelo(sis, poc, coords)
    print(f"Pressão shape: {out['p'].shape}")
    print(f"Permeabilidade shape: {out['k'].shape}")
