# Instruções para Obtenção de Dados Reais de Poços Brasileiros (ANP)

**Autor:** Luiz Tiago Wilcke
**Projeto:** Framework PINN para Reservatórios

Para utilizar dados reais de poços do Pré-Sal ou de outras bacias brasileiras neste framework, siga os passos abaixo. O sistema foi projetado para carregar automaticamente arquivos `.LAS` colocados na pasta `data/`.

## 1. Acesso ao BDEP (Banco de Dados de Exploração e Produção)
A Agência Nacional do Petróleo (ANP) disponibiliza dados públicos através do portal BDEP.

1.  Acesse: [http://bdep.anp.gov.br/](http://bdep.anp.gov.br/)
2.  Utilize o **Painel Dinâmico** ou o **Webmaps** para localizar poços de interesse (ex: Campo de Lula, Búzios).
3.  Solicite o download dos arquivos de perfil compostos (Composite Logs) ou perfis digitais em formato **LAS**.

## 2. Repositórios Alternativos (GitHub/Kaggle)
Alguns datasets já processados podem ser encontrados na comunidade:
*   Procure por "Brazil Pre-Salt Well Logs" ou "Volve Dataset" (Equinor - Mar do Norte, mas excelente para testes).
*   Verifique se o arquivo possui as curvas: `GR` (Gamma Ray), `RT` (Resistividade), `NPHI` (Neutrão) ou `RHOB` (Densidade).

## 3. Como Importar no Framework
1.  Baixe o arquivo `.LAS`.
2.  Renomeie (opcional) para algo simples, ex: `poco_real_01.las`.
3.  Mova o arquivo para a pasta `data/` dentro do diretório do projeto:
    ```
    /home/luiztiagow1987/Área de trabalho/ReservasDePetroleo/data/
    ```
4.  Ao rodar o treinamento (`main.py`), o módulo `CarregadorPoco` detectará automaticamente o arquivo e substituirá os dados sintéticos (Mock) pelos dados reais.

## 4. Variáveis Esperadas
O framework busca pelas seguintes variáveis (mnemônicos comuns):
*   `GR`, `GAM`, `GAMMA`: Raios Gama
*   `RT`, `RES`, `ILD`: Resistividade Profunda
*   `NPHI`, `NEU`: Porosidade Neutrão
*   `RHOB`, `DEN`: Densidade

> **Nota:** Se nenhum arquivo for encontrado, o sistema gerará automaticamente um **Mock do Pré-Sal** (Carbonatos, Profundidade > 5000m) para validação do código.
