
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

class Visualizador:
    """
    Classe responsável por gerar gráficos e visualizações do modelo PINN.
    """
    def __init__(self, output_dir="graficos"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def plotar_curva_loss(self, historico_loss, nome_arquivo="loss_treinamento.png"):
        """
        Plota a evolução da Loss durante o treinamento.
        """
        if not historico_loss:
            print("[Visualizador] Histórico de Loss vazio. Pulando gráfico.")
            return

        plt.figure(figsize=(10, 6))
        plt.plot(historico_loss, label='Treinamento Loss', color='blue', linewidth=2)
        plt.title('Evolução da Função de Perda Total', fontsize=14)
        plt.xlabel('Época', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        plt.tight_layout()
        
        caminho = os.path.join(self.output_dir, nome_arquivo)
        plt.savefig(caminho)
        plt.close()
        print(f"[Visualizador] Gráfico de Loss salvo em: {caminho}")

    def gerar_grid_2d(self, z_fixo=0.5, t_fixo=0.0, resolucao=50):
        """
        Gera uma malha 2D (x, y) com z e t fixos para inferência.
        Retorna tensor de coordenadas (1, resolucao*resolucao, 4).
        """
        x = np.linspace(0, 1, resolucao)
        y = np.linspace(0, 1, resolucao)
        X, Y = np.meshgrid(x, y)
        
        # Flatten para lista de pontos
        X_flat = X.flatten()
        Y_flat = Y.flatten()
        
        Z_flat = np.full_like(X_flat, z_fixo)
        T_flat = np.full_like(X_flat, t_fixo)
        
        coords = np.stack([X_flat, Y_flat, Z_flat, T_flat], axis=1)
        coords_tensor = torch.tensor(coords, dtype=torch.float32).unsqueeze(0) # Batch dummy = 1
        
        return coords_tensor, X, Y

    def plotar_fatias_2d(self, modelo, sismica, poco, z_fixo=0.5, t_fixo=1.0, nome_prefixo="predicao"):
        """
        Gera heatmaps das propriedades (p, sw, k, phi) para um slice Z fixo.
        """
        modelo.eval()
        
        coords_tensor, X, Y = self.gerar_grid_2d(z_fixo, t_fixo)
        
        # Ajustar Batch/Channel dos inputs
        # Esperado: (B, C, D, H, W) = (1, 1, 50, 50, 100)
        
        # Se for 3D: (D, H, W) -> (1, 1, D, H, W)
        if sismica.dim() == 3:
             sismica = sismica.unsqueeze(0).unsqueeze(0)
        
        # Se for 4D: (1, D, H, W) ou (C, D, H, W) -> (1, C, D, H, W)
        # Assumindo que 4D pode ser (Channel, D, H, W) vindo do dataset com unsqueeze,
        # ou (Batch, D, H, W) se falhar canal.
        elif sismica.dim() == 4: 
             sismica = sismica.unsqueeze(0)
        
        # Se poço não tiver batch, add
        if poco.dim() == 2:
            poco = poco.unsqueeze(0)
            
        with torch.no_grad():
            saida = modelo(sismica, poco, coords_tensor)
            
        # Extrair campos e reshape para grid (H, W)
        campos = ['p', 'sw', 'k', 'phi']
        titulos = {
            'p': f'Pressão (Z={z_fixo}, T={t_fixo})',
            'sw': f'Saturação de Água (Z={z_fixo}, T={t_fixo})',
            'k': 'Permeabilidade Estimada (K)',
            'phi': 'Porosidade Estimada (Phi)'
        }
        
        cmap = {'p': 'jet', 'sw': 'Blues', 'k': 'viridis', 'phi': 'magma'}

        for campo in campos:
            val = saida[campo].cpu().numpy().reshape(X.shape)
            
            plt.figure(figsize=(8, 6))
            im = plt.contourf(X, Y, val, levels=50, cmap=cmap.get(campo, 'viridis'))
            plt.colorbar(im, label=campo)
            plt.title(titulos[campo])
            plt.xlabel('X (Normalizado)')
            plt.ylabel('Y (Normalizado)')
            
            caminho = os.path.join(self.output_dir, f"{nome_prefixo}_{campo}.png")
            plt.savefig(caminho)
            plt.close()
            print(f"[Visualizador] Mapa de {campo} salvo em: {caminho}")

    def plotar_incerteza_2d(self, bayesiana, sismica, poco, z_fixo=0.5, t_fixo=1.0):
        """
        Usa IncertezaBayesiana para plotar Média e Desvio Padrão.
        """
        coords_tensor, X, Y = self.gerar_grid_2d(z_fixo, t_fixo)
        
        # Ajustes de Batch
        if sismica.dim() == 3: sismica = sismica.unsqueeze(0).unsqueeze(0)
        elif sismica.dim() == 4: sismica = sismica.unsqueeze(0)
        
        if poco.dim() == 2: poco = poco.unsqueeze(0)
        
        inputs = (sismica, poco, coords_tensor)
        
        # Predizer Distribuição para Pressão
        dist_p = bayesiana.predizer_distribuicao(inputs, campo_alvo='p')
        stats = bayesiana.calcular_estatisticas(dist_p)
        
        # Reshape (Batch=1, Pontos, 1) -> (H, W)
        media_p = stats['media'][0, :, 0].reshape(X.shape)
        std_p = stats['std'][0, :, 0].reshape(X.shape)
        
        # Plotar Média
        plt.figure(figsize=(8, 6))
        plt.contourf(X, Y, media_p, levels=50, cmap='jet')
        plt.colorbar(label='P (Média)')
        plt.title(f'Pressão Média (Bayesiana) - Z={z_fixo}')
        plt.savefig(os.path.join(self.output_dir, "incerteza_p_media.png"))
        plt.close()
        
        # Plotar Desvio Padrão
        plt.figure(figsize=(8, 6))
        plt.contourf(X, Y, std_p, levels=50, cmap='inferno')
        plt.colorbar(label='Std Dev')
        plt.title(f'Incerteza da Pressão (Desvio Padrão) - Z={z_fixo}')
        plt.savefig(os.path.join(self.output_dir, "incerteza_p_std.png"))
        plt.close()
        
        print(f"[Visualizador] Mapas de Incerteza salvos.")
