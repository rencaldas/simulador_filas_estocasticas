# Simulador de filas estocasticas

Entrega com simulacao de eventos discretos para sistemas M/M/1, M/M/c,
trafego autossimilar e processo de chegada modulado por cadeia de Markov.

## Execucao

```bash
pip install -r requirements.txt
python simulador_filas_estocasticas.py
```

O simulador usa `simpy` quando a biblioteca esta instalada. Caso contrario,
executa um motor nativo de eventos discretos equivalente, preservando os
arquivos de saida.

Interface grafica opcional:

```bash
python interface_grafica.py
```

A interface possui botao para gerar novamente as metricas, os graficos em
PNG/PDF e o relatorio PDF.

## Saidas principais

- `relatorio_tecnico_simulacao_filas.pdf`
- `simulador_filas_estocasticas.py`
- `interface_grafica.py`
- `dados/metricas_simuladas.csv`
- `dados/metricas_teoricas_mm_c.csv`
- `dados/analise_sensibilidade.csv`
- `graficos/01_fila_media.png` e `.pdf`
- `graficos/02_tempo_medio.png` e `.pdf`
- `graficos/03_distribuicao_estados_markovianos.png` e `.pdf`
- `graficos/04_serie_temporal_autossimilar.png` e `.pdf`
