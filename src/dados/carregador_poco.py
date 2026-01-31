import pandas as pd
import numpy as np
import os
import glob
try:
    import lasio
except ImportError:
    lasio = None

class CarregadorPoco:
    """
    Classe para carregar perfis de poço (logs).
    Prioridade:
    1. Arquivos .LAS reais na pasta 'data/'
    2. Mock Sintético do Pré-Sal Brasileiro (caso nenhum arquivo seja encontrado)
    """
    def __init__(self, diretorio_dados='data'):
        self.diretorio_dados = diretorio_dados
        self.dados = None
        self.curvas = []
        self.metadados = {'nome': 'Desconhecido', 'campo': 'Desconhecido'}

    def procurar_arquivo_las(self):
        """Busca por arquivos .las no diretorio de dados."""
        if not os.path.exists(self.diretorio_dados):
            os.makedirs(self.diretorio_dados, exist_ok=True)
            return None
            
        arquivos = glob.glob(os.path.join(self.diretorio_dados, "*.las"))
        if arquivos:
            print(f"Arquivo LAS real encontrado: {arquivos[0]}")
            return arquivos[0]
        return None

    def carregar_dados(self):
        """
        Carrega dados reais ou gera mock.
        """
        arquivo_real = self.procurar_arquivo_las()
        
        if arquivo_real and lasio:
            try:
                las = lasio.read(arquivo_real)
                self.dados = las.df().reset_index() # Depth vira coluna
                self.curvas = list(self.dados.columns)
                
                # Tentar extrair metadados
                try:
                    self.metadados['nome'] = las.well.WELL.value
                    self.metadados['campo'] = las.well.FLD.value
                except:
                    pass
                    
                print(f"Dados reais carregados do poço: {self.metadados['nome']}")
                
                # Padronizar nomes de colunas (GR, RT, NPHI)
                self._padronizar_colunas()
                
            except Exception as e:
                print(f"Erro ao ler arquivo LAS: {e}. Revertendo para Mock.")
                self.gerar_mock_pre_sal()
        else:
            print("Nenhum dado real encontrado em 'data/'. Gerando Mock do Pré-Sal Brasileiro.")
            self.gerar_mock_pre_sal()
            
        return self.dados

    def _padronizar_colunas(self):
        """Tenta renomear colunas para o padrão interno."""
        mapeamento = {
            'GAM': 'GR', 'GAMMA': 'GR',
            'ILD': 'RT', 'RES': 'RT', 'RDEP': 'RT',
            'NEU': 'NPHI', 'PHI': 'NPHI'
        }
        self.dados.rename(columns=mapeamento, inplace=True)

    def gerar_mock_pre_sal(self):
        """
        Gera dados sintéticos inspirados no Pré-Sal Brasileiro.
        Características:
        - Profundidade: 5000m a 5500m
        - Litologia: Carbonatos (Microbialitos/Estromatólitos)
        - Baixo GR (Carbonatos limpos), Alta Resistividade (Óleo)
        """
        profundidade = np.linspace(5000, 5500, 1000)
        
        # Gamma Ray (GR): Carbonatos do pré-sal têm baixo GR (10-30 API), com picos de folhelho
        # Adicionando alternância de camadas
        gr = 20 + 5 * np.sin(0.05 * profundidade) + np.random.normal(0, 2, 1000)
        # Inserindo camadas de folhelho (alto GR)
        indices_folhelho = np.random.choice(range(1000), 50)
        gr[indices_folhelho] += 80
        
        # Resistividade (RT): Alta em zonas de óleo (carbonatos)
        # Log-normal
        rt = np.exp(3 + 1.0 * np.cos(0.05 * profundidade)) + np.random.normal(0, 0.5, 1000)
        
        # Porosidade (NPHI): Variável em carbonatos (0.05 a 0.20)
        nphi = 0.15 - 0.05 * (gr / 100) + np.random.normal(0, 0.02, 1000)
        nphi = np.clip(nphi, 0.01, 0.25)
        
        self.dados = pd.DataFrame({
            'DEPTH': profundidade,
            'GR': gr,
            'RT': rt,
            'NPHI': nphi
        })
        self.curvas = ['DEPTH', 'GR', 'RT', 'NPHI']
        self.metadados['nome'] = 'WELL-MOCK-PRE-SAL'
        self.metadados['campo'] = 'BACIA DE SANTOS'

    def pre_processar(self, colunas_interesse=['GR', 'RT', 'NPHI']):
        """
        Limpa e normaliza os dados.
        """
        if self.dados is None:
            self.carregar_dados()
            
        # Verificar se colunas existem, senão preencher com zeros (fallback)
        df_proc = pd.DataFrame()
        if 'DEPTH' in self.dados.columns:
            df_proc['DEPTH'] = self.dados['DEPTH']
        else:
             df_proc['DEPTH'] = self.dados.index # Assume index é profundidade se não tiver coluna
             
        for col in colunas_interesse:
            if col in self.dados.columns:
                df_proc[col] = self.dados[col]
            else:
                print(f"Aviso: Coluna {col} não encontrada. Criando zeros.")
                df_proc[col] = 0.0
        
        # Limpeza
        df_proc.ffill(inplace=True)
        df_proc.bfill(inplace=True)
        
        # Normalização Min-Max para Features (manter Depth original para plot)
        features = df_proc[colunas_interesse]
        df_norm = (features - features.min()) / (features.max() - features.min() + 1e-8)
        
        df_final = pd.concat([df_proc[['DEPTH']], df_norm], axis=1)
        return df_final

if __name__ == "__main__":
    loader = CarregadorPoco()
    df = loader.carregar_dados()
    print(df.head())
    print(loader.metadados)
