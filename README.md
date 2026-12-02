# Detecção de terremotos com CNN sobre espectrogramas

Projeto final da disciplina Tópicos Especiais (machine learning aplicado a dados geofísicos), PPGEEC/UFRN.
Autor: Pedro Rêgo Vilar Neto.

## Objetivo

Classificar registros sísmicos de 1 minuto como terremoto ou ruído com uma CNN aplicada a espectrogramas e comparar com o detector clássico STA/LTA, principalmente nos terremotos fracos. O STA/LTA decide só pela energia do sinal. A ideia é que a CNN aprenda a forma do sinal em tempo e frequência e detecte eventos que quase não mudam a energia.

## Dados

Os dados são do STEAD (Stanford Earthquake Dataset, Mousavi et al., 2019), na versão do SeisBench: registros de 60 s a 100 Hz com três componentes (Z, N e E), rotulados como terremoto ou ruído, com chegada das ondas P e S, magnitude e SNR nos metadados.

O arquivo completo tem 91 GB. Como o servidor do SeisBench aceita leitura por faixa de bytes, o script de preparação baixa só os metadados (cerca de 400 MB) e os traços escolhidos (72 KB cada, cerca de 720 MB no total). Os dados não estão no repositório e ocupam cerca de 1,5 GB em disco depois de preparados.

O subconjunto tem 5000 terremotos e 5000 ruídos dos canais HH e EH, com os terremotos sorteados de forma estratificada por SNR e magnitude. A divisão em treino, validação e teste é por estação (70%, 15% e 15%), então nenhuma estação aparece em dois conjuntos. Depois da limpeza sobram 9780 registros, e o teste tem 750 terremotos e 676 ruídos de 180 estações. A estratificação não fica perfeitamente uniforme porque algumas combinações quase não existem no STEAD: nos canais HH e EH há só 6 terremotos com SNR abaixo de 5 dB e magnitude acima de 4, e eles entram todos.

## Como instalar e rodar

Com Python 3.12:

```bash
git clone https://github.com/pedrorvn/detec-o-terremoto-cnn.git
cd detec-o-terremoto-cnn
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# baixa e prepara os dados em data/stead/ (cerca de 20 minutos, depende da rede)
python -m src.prepare_data

# roda o projeto de ponta a ponta e gera as figuras em figures/
jupyter nbconvert --to notebook --execute --inplace notebooks/deteccao_terremotos.ipynb
```

Na primeira execução o notebook também baixa uma amostra de 600 traços (cerca de 30 s) para a figura do viés dos canais. Depois disso leva cerca de 3 minutos num Mac com Apple Silicon (usa a GPU via MPS se estiver disponível, senão a CPU). As sementes são fixas. Na MPS algumas operações não são determinísticas, então os números podem variar um pouco na terceira casa decimal.

## Estrutura

- `src/data.py`: download parcial do STEAD e leitura do subconjunto
- `src/subset.py`: escolha do subconjunto balanceado e divisão por estação
- `src/prepare_data.py`: prepara os dados de ponta a ponta e remove registros com problemas
- `src/preprocess.py`: filtro, normalização, espectrogramas e a versão deslocada dos registros
- `src/stalta.py`: STA/LTA do ObsPy
- `src/model.py`: a CNN e o treino
- `src/metrics.py`: métricas, escolha de limiar e recall por faixa
- `notebooks/deteccao_terremotos.ipynb`: o projeto completo com as análises (também em HTML)
- `figures/`: figuras finais
- `relatorio/`: relatório completo em PDF (e o HTML de onde ele é gerado)
- `apresentacao/`: slides em Beamer (`slides.tex`) e o PDF

## Método

Cada registro tem a média removida, passa por um passa-banda de 1 a 45 Hz e é normalizado pelo pico das três componentes. Os espectrogramas das três componentes (janelas de 1 s com 50% de sobreposição, de 1 a 45 Hz, em log) formam uma imagem de 3 x 45 x 119.

A CNN tem 3 blocos de convolução com ReLU e max pooling (16, 32 e 64 filtros), uma camada densa de 64 neurônios com dropout de 0,5 e saída sigmoide, treinada com entropia cruzada binária e Adam. São cerca de 310 mil parâmetros e 30 s de treino. Durante o treino, cada espectrograma é deslocado no tempo por um valor sorteado (seção "Cuidados com os dados"). O resultado é a média de 3 sementes.

O STA/LTA usa o `classic_sta_lta` do ObsPy na componente Z filtrada. As janelas (STA de 1 s e LTA de 5 s) e o limiar foram escolhidos na validação pelo maior F1. Uma LTA de 10 s piora muito o resultado, porque no STEAD a onda P chega em média aos 7 s e o ObsPy zera a razão durante a primeira janela LTA.

## Cuidados com os dados

Os primeiros resultados da CNN eram bons demais, e boa parte do trabalho foi descobrir por quê. Antes do resultado final retirei estas diferenças entre as classes que não vêm do sismo:

- O canal HN aparece em 25% dos ruídos e em nenhum terremoto. Nos canais BH, os terremotos não têm energia acima de cerca de 20 Hz nem antes da onda P (-95 dB contra -35 dB nos ruídos). Por isso usei só HH e EH, na mesma proporção nas duas classes.
- 170 registros com uma componente inteira zerada (168 eram ruído) e 50 com lacunas de 2 s ou mais sem sinal (48 ruídos e 2 terremotos) foram retirados. Nos terremotos, o nível de ruído usado como referência para achar lacunas é medido só antes da P. Medido no registro todo, num terremoto forte o evento dominava a referência e o ruído normal antes da P parecia lacuna, o que na primeira versão retirou 222 terremotos fortes por engano.
- No STEAD a onda P chega quase sempre nos primeiros 10 s. A CNN treinada sem cuidado teve F1 de 0,989 no teste, mas recall de 0,007 quando a P foi deslocada para 20 a 50 s: ela tinha aprendido a posição do evento na janela. Com deslocamentos aleatórios no treino, o recall fica igual nas duas versões do teste.

![Viés dos canais](figures/03_vies_canais.png)

![Teste de deslocamento](figures/08_teste_deslocamento.png)

## Resultados

No teste, o STA/LTA teve precisão de 0,887, recall de 0,865 e F1 de 0,876. A CNN teve F1 entre 0,963 e 0,970 nas 3 sementes, e o resultado é quase igual no teste com a P deslocada. A CNN da semente 0 perdeu 30 dos 750 terremotos e deu 15 alarmes falsos em 676 ruídos. O STA/LTA perdeu 101 e deu 83 alarmes falsos.

A vantagem da CNN aparece nos terremotos fracos: abaixo de 5 dB de SNR o STA/LTA detecta 46% dos terremotos e a CNN 85%. Entre 5 e 10 dB são 65% contra 93%. A partir de 20 dB o STA/LTA detecta todos e a CNN entre 98% e 100%. Por magnitude a CNN fica entre 0,95 e 0,98 de recall e o STA/LTA entre 0,83 e 0,94.

![Recall por SNR e magnitude](figures/07_recall_snr_magnitude.png)

![Exemplos de acertos e erros](figures/09_exemplos_acertos_erros.png)

Dos terremotos que a CNN perde, a maioria tem SNR abaixo de 10 dB, e alguns são eventos de magnitude acima de 3 a mais de 190 km, que são raros no treino. Os 15 alarmes falsos vêm de 10 estações, e 8 deles de só 3, o que indica que o ruído de algumas estações se parece mais com terremoto.

## Limitações

- Os testes usam janelas de 60 s já cortadas, e não registro contínuo. Numa varredura de dias de dados os alarmes falsos pesariam muito mais.
- Ainda sobra uma diferença fraca entre as classes no trecho antes da P: uma regressão logística só com esse trecho separa as classes com AUC de 0,635.
- O subconjunto foi estratificado por SNR e magnitude, então as métricas gerais não representam a distribuição original do STEAD.
- Só foram usados canais HH e EH.

## Referências

- Mousavi, S. M., Sheng, Y., Zhu, W., Beroza, G. C. (2019). STanford EArthquake Dataset (STEAD): A Global Data Set of Seismic Signals for AI. IEEE Access.
- Woollam, J. et al. (2022). SeisBench: A Toolbox for Machine Learning in Seismology. Seismological Research Letters.
- Beyreuther, M. et al. (2010). ObsPy: A Python Toolbox for Seismology. Seismological Research Letters.
