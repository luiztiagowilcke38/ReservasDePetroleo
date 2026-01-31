import torch
import torch.nn as nn
import torch.nn.functional as F

class EncoderSismico(nn.Module):
    """
    Encoder 3D CNN para extrair features de blocos sísmicos (cubos).
    Entrada: Tensor (Batch, 1, D, H, W)
    Saída: Vetor de features (Batch, Embedding_Dim)
    """
    def __init__(self, dim_entrada=1, dim_saida=128):
        super(EncoderSismico, self).__init__()
        
        # Camadas convolucionais 3D
        self.conv1 = nn.Conv3d(dim_entrada, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(32)
        self.pool1 = nn.MaxPool3d(2)
        
        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(64)
        self.pool2 = nn.MaxPool3d(2)
        
        self.conv3 = nn.Conv3d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm3d(128)
        self.pool3 = nn.MaxPool3d(2)
        
        # Global Average Pooling para reduzir dimensões espaciais
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        
        # Projeção final
        self.fc = nn.Linear(128, dim_saida)

    def forward(self, x):
        # x shape: (B, 1, D, H, W)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        x = self.global_pool(x)
        x = torch.flatten(x, 1) # (B, 128)
        
        x = self.fc(x)
        return x

if __name__ == "__main__":
    # Teste rápido
    modelo = EncoderSismico()
    entrada = torch.randn(2, 1, 50, 50, 50) # Batch de 2 cubos 50x50x50
    saida = modelo(entrada)
    print(f"Shape saida sísmica: {saida.shape}") # Esperado: (2, 128)
