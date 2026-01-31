import torch

class FisicaReservatorio:
    """
    Define as equações diferenciais parciais (PDEs) para o fluxo em meios porosos.
    """
    def __init__(self, viscosidade=1.0, compressibilidade=1e-5):
        self.mu = viscosidade
        self.ct = compressibilidade

    def lei_de_darcy(self, p, k, x):
        """
        Calcula a velocidade de Darcy u = -(k/mu) * grad(p)
        Aqui assumimos k escalar e isotrópico por simplicidade inicial, 
        mas pode ser expandido para tensor.
        """
        # Gradiente da pressão (dp/dx, dp/dy, dp/dz)
        grad_p = torch.autograd.grad(p, x, grad_outputs=torch.ones_like(p), create_graph=True)[0]
        
        # Velocidade
        u = -(k / self.mu) * grad_p
        return u

    def residuo_continuidade(self, p, x, t, k, phi, rho_0):
        """
        Resíduo da equação da continuidade (Conservação de Massa):
        phi * ct * dp/dt - div( (k/mu) * grad(p) ) = 0 (sem fonte/sumidouro)
        """
        # Derivada temporal da pressão
        dp_dt = torch.autograd.grad(p, t, grad_outputs=torch.ones_like(p), create_graph=True)[0]
        
        # Velocidade de Darcy
        # Assumindo rho constante para simplificação (incompressível ou levemente compressível)
        grad_p = torch.autograd.grad(p, x, grad_outputs=torch.ones_like(p), create_graph=True)[0]
        termo_fluxo = (k / self.mu) * grad_p
        
        # Divergente do fluxo
        # O divergente é a soma das derivadas parciais de cada componente do fluxo em relação à sua coordenada
        div_fluxo = 0
        for i in range(termo_fluxo.shape[1]): # dimensão espacial
             div_fluxo += torch.autograd.grad(termo_fluxo[:, i], x, grad_outputs=torch.ones_like(termo_fluxo[:, i]), create_graph=True)[0][:, i]

        # Resíduo
        res = (phi * self.ct * dp_dt.squeeze()) - div_fluxo
        return res

    def perda_fisica(self, modelo_pinn, x_colocacao, t_colocacao):
        """
        Calcula a perda (loss) associada à física nos pontos de colocação.
        """
        x_colocacao.requires_grad = True
        t_colocacao.requires_grad = True
        
        # Predições da rede
        # Saídas esperadas: Pressão (p), Permeabilidade (k), Porosidade (phi)
        # O modelo deve retornar esses 3 mapas.
        saidas = modelo_pinn(x_colocacao, t_colocacao)
        p = saidas['p']
        k = saidas['k'] # A rede infere K também
        phi = saidas['phi'] # A rede infere Phi também (ou é fixo)
        
        res = self.residuo_continuidade(p, x_colocacao, t_colocacao, k, phi, rho_0=1.0)
        
        return torch.mean(res ** 2)
