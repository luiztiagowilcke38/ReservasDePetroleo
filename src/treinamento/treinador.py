import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.fisica.equacoes import FisicaReservatorio
from src.incerteza.bayesiano import IncertezaBayesiana

class Treinador:
    def __init__(self, modelo, dataset, epocas=10, batch_size=2, learning_rate=1e-3):
        self.modelo = modelo
        self.dataset = dataset
        self.epocas = epocas
        self.batch_size = batch_size
        
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.otimizador = optim.Adam(modelo.parameters(), lr=learning_rate)
        
        self.fisica = FisicaReservatorio()
        self.criterio_dados = nn.MSELoss()
        
        # Pesos das perdas
        self.lambda_fisica = 0.5
        self.lambda_dados = 1.0
        
        self.historico_loss = []

    def converter_perfil_para_propriedade(self, poco_seq):
        """
        Realiza uma petrofísica simplificada para gerar labels de treino.
        Entrada: (Batch, Seq, 3) -> [GR, RT, NPHI]
        Saída: (Batch, Seq, 2) -> [Phi, Sw] (Labels Aproximados)
        """
        # GR (0-1), RT (0-1), NPHI (0-1) vindos do Dataset
        gr = poco_seq[:, :, 0]
        rt = poco_seq[:, :, 1]
        nphi = poco_seq[:, :, 2]
        
        # 1. Porosidade (Phi) ~ NPHI
        # Assumindo NPHI já é porosidade neutron (0-45%)
        phi = nphi 
        
        # 2. Saturação de Água (Sw) via Archie (Simplificado)
        # Sw^n = (a * Rw) / (Phi^m * Rt)
        # Usando constantes genéricas para mock: m=2, n=2, a=1, Rw=0.05
        # Rt normalizado é ruim aqui, deveríamos usar real.
        # Mas como é mock/normalizado, vamos aproximar:
        # Alto RT -> Baixo Sw (Óleo)
        # Baixo RT -> Alto Sw (Água)
        sw = 1.0 - rt # Inversamente proporcional à resistividade normalizada
        
        return torch.stack([phi, sw], dim=2)

    def treinar(self):
        print("Iniciando treinamento do Framework PINN...")
        self.modelo.train()
        
        for epoca in range(self.epocas):
            loss_total_acumulada = 0
            
            for batch_idx, (sismica, poco_seq, coords_colocacao) in enumerate(self.dataloader):
                self.otimizador.zero_grad()
                
                # Debug Shape
                if batch_idx == 0:
                     print(f"DEBUG: Sismica Shape from DataLoader: {sismica.shape}")
                
                # Forward na Física (Pontos de Colocação)
                
                # --- 2. Perda Física (PDEs) ---
                # Habilitar gradientes para coords de colocação
                coords_colocacao.requires_grad = True
                
                # Adicionar dimensão de canal se não existir: (B, D, H, W) -> (B, 1, D, H, W)
                if sismica.dim() == 4:
                    sismica = sismica.unsqueeze(1)
                
                # Predição da PINN nesses pontos
                predicoes_fisica = self.modelo(sismica, poco_seq, coords_colocacao)
                p = predicoes_fisica['p']
                k = predicoes_fisica['k']
                phi = predicoes_fisica['phi']
                
                # Calcular gradientes para Lei de Darcy e Continuidade
                # Equação: div( (k/mu) * grad(p) ) = phi * ct * dp/dt
                # Considerando coordenadas (Batch, N, 4) -> (x,y,z,t)
                
                # Gradiente de P em relação às coordenadas (x,y,z,t)
                grad_p = torch.autograd.grad(
                    outputs=p,
                    inputs=coords_colocacao,
                    grad_outputs=torch.ones_like(p),
                    create_graph=True,
                    retain_graph=True
                )[0]
                
                # Extraindo derivadas
                dp_dx = grad_p[:, :, 0]
                dp_dy = grad_p[:, :, 1]
                dp_dz = grad_p[:, :, 2]
                dp_dt = grad_p[:, :, 3]
                
                # Forçando o shape correto (N, C, D, H, W)
                # Sabemos que (D,H,W) = (50,50,100) e Batch=Masked
                # Vamos usar view para garantir
                if sismica.numel() == self.batch_size * 50 * 50 * 100:
                    sismica = sismica.view(self.batch_size, 1, 50, 50, 100)
                else:
                    # Fallback (caso batch final seja menor)
                    sismica = sismica.view(sismica.size(0), 1, 50, 50, 100)
                # Velocidade de Darcy (simplificada, k escalar)
                # u = - (k/mu) * grad_p
                # Assumindo mu=1 e desprezando gravidade por enquanto
                ux = -k[:,:,0] * dp_dx
                uy = -k[:,:,0] * dp_dy
                uz = -k[:,:,0] * dp_dz
                
                # Divergente da velocidade (dux/dx + duy/dy + duz/dz)
                # Precisamos derivar ux, uy, uz em relação a x, y, z
                # Isso requer segundas derivadas
                
                # Derivada de ux em relação a x
                grad_ux = torch.autograd.grad(ux, coords_colocacao, torch.ones_like(ux), create_graph=True, retain_graph=True)[0]
                dux_dx = grad_ux[:, :, 0]
                
                grad_uy = torch.autograd.grad(uy, coords_colocacao, torch.ones_like(uy), create_graph=True, retain_graph=True)[0]
                duy_dy = grad_uy[:, :, 1]
                
                grad_uz = torch.autograd.grad(uz, coords_colocacao, torch.ones_like(uz), create_graph=True, retain_graph=True)[0]
                duz_dz = grad_uz[:, :, 2]
                
                div_u = dux_dx + duy_dy + duz_dz
                
                # Termo de acúmulo (Compressibilidade)
                acumulo = phi[:,:,0] * 1e-5 * dp_dt # ct=1e-5
                
                # Resíduo: Acumulo + Divergente = 0 (Conservação)
                residuo = acumulo + div_u
                
                loss_fisica = torch.mean(residuo**2)
                
                # Regularização suave para manter porosidade e Sw realistas
                loss_reg = torch.mean(torch.relu(-p)) + torch.mean(torch.relu(phi - 1)) + torch.mean(torch.relu(-phi))
                
                loss_total = (self.lambda_fisica * loss_fisica) + loss_reg
                
                # --- 3. Perda de Dados (dummy para exemplo) ---
                # Apenas para garantir que o loop roda
                targets = self.converter_perfil_para_propriedade(poco_seq)
                phi_pred_mean = phi.mean(dim=1, keepdim=True)
                phi_target_mean = targets[:,:,0].mean(dim=1, keepdim=True)
                loss_dados = self.criterio_dados(phi_pred_mean, phi_target_mean)
                
                loss_final = loss_total + (self.lambda_dados * loss_dados)
                
                loss_final.backward()
                self.otimizador.step()
                
                loss_total_acumulada += loss_final.item()
            
            print(f"Epoca {epoca+1}/{self.epocas} - Loss: {loss_total_acumulada:.4f}")
            self.historico_loss.append(loss_total_acumulada)
            
    def salvar_checkpoint(self, caminho="checkpoints/modelo_pinn.pth"):
        torch.save(self.modelo.state_dict(), caminho)
        print(f"Modelo salvo em {caminho}")

    def obter_historico_loss(self):
        return self.historico_loss

if __name__ == "__main__":
    # Teste
    from src.modelos.pinn_completa import PINNCompleta
    from src.dados.dataset_reservatorio import DatasetReservatorio
    
    ds = DatasetReservatorio(tamanho_epoch=10)
    model = PINNCompleta()
    trainer = Treinador(model, ds, epocas=2)
    trainer.treinar()
