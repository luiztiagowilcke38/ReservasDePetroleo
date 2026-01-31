# Framework PINN para Estimativa de STOOIP e Caracterização de Reservatórios

**Autor:** Luiz Tiago Wilcke


## Visão Geral
Este projeto implementa um framework de **Redes Neurais Informadas pela Física (PINNs)** para a indústria de Óleo e Gás. O objetivo é prever o volume de óleo in-situ (STOOIP) e as propriedades do reservatório (permeabilidade, porosidade) integrando dados sísmicos 3D e perfis de poço com as leis físicas fundamentais do fluxo em meios porosos.

## Metodologia
A solução integra:
1.  **Lei de Darcy e Conservação de Massa** como termos de regularização na função de perda da rede neural.
2.  **Arquitetura Multimodal**: Fusão de dados de sísmica (tensores 3D) e poços (séries temporais) usando Encoders dedicados.
3.  **Mecanismo de Atenção (Transformers)**: Para capturar correlações espaciais de longo alcance no reservatório.
4.  **Quantificação de Incerteza**: Abordagem Bayesiana via Monte Carlo Dropout para estimar intervalos de confiança (P10, P50, P90).

## Fundamentação Matemática

### Equações Governantes
O modelo minimiza o resíduo da equação de fluxo monofásico em meio poroso/compressível:

$$ \frac{\partial (\phi \rho)}{\partial t} - \nabla \cdot \left( \rho \frac{\mathbf{K}}{\mu} \nabla p \right) = q $$

Onde:
*   $\mathbf{K}$: Tensor de Permeabilidade
*   $\mu$: Viscosidade
*   $p$: Pressão de poro
*   $\phi$: Porosidade

### Estimativa de STOOIP
O volume de óleo é calculado probabilisticamente:

$$ STOOIP = \frac{V_{bulk} \cdot \phi \cdot (1 - S_w)}{B_o} $$

## Estrutura do Projeto
- `src/dados/`: Módulos de carregamento e pré-processamento (Segyio, Lasio).
- `src/fisica/`: Implementação das equações diferenciais parciais (PDEs).
- `src/modelos/`: Arquiteturas de Deep Learning (PINN, Transformers).
- `src/incerteza/`: Módulos Bayesianos (MC Dropout).
- `src/treinamento/`: Loops de otimização.

## Requisitos
Instale as dependências com:
```bash
pip install -r requirements.txt
```
