# COVID-19 · Quem vai precisar de UTI, e quanto confiar na resposta

Previsão de internação em UTI com dados reais do Hospital Sírio-Libanês (385 internações), usando só as primeiras 2 horas de cada paciente. O notebook quantifica também a incerteza de cada previsão.

![Trajetórias dos pacientes em 3D no espaço dos componentes principais](docs/media/trajetorias.webp)

`Python` · `pandas` · `scikit-learn` · `SciPy` · predição conformal · gráficos 3D interativos em HTML (`GSAP` · `Motion` · `Tailwind`)

> Projeto educacional. Não é dispositivo médico nem apoio à decisão clínica.

## Principais achados

| Achado | Resultado |
|---|---|
| A receita comum no Kaggle (`ffill` + `bfill`) preenche células com valores **do futuro** | **53 %** das células preenchidas |
| Esse vazamento infla a AUROC | **+0,04 a +0,06** nos 3 modelos |
| Modelo honesto (gradient boosting, só as primeiras 2 h) | AUROC **0,753** [IC 95 %: 0,700 a 0,804] |
| Predição conformal com α = 10 % | cobertura de **96 %**, mas **78 %** dos casos ficam ambíguos |
| Mais exames ausentes → **menos** incerteza do ensemble | ρ = **−0,51** |

Sem o vazamento, o modelo acerta bem menos do que os notebooks públicos costumam mostrar. A predição conformal deixa isso explícito: com 90 % de garantia, a maioria dos pacientes cai no conjunto "UTI ou não UTI", ou seja, os dados das primeiras 2 horas não bastam para separá-los. E quando faltam exames os modelos concordam mais, não menos: sem exames, as árvores decidem quase só pela idade, o que é estável entre as reamostras. Uma previsão estável não é necessariamente bem informada.

![Nuvem 3D de risco × incerteza × famílias de exames ausentes](docs/media/incerteza.webp)

## O que tem no notebook

[`02_dinamica_clinica_sinais_incerteza.ipynb`](notebooks/02_dinamica_clinica_sinais_incerteza.ipynb). Cada célula de código tem uma explicação antes, a seed é fixa e há uma seção de vieses e limitações.

1. **Coorte e ausências:** 231 colunas, metade das células vazias, e um teste de se o vazio carrega informação.
2. **Vazamento temporal:** a receita do Kaggle comparada com um pipeline que só usa o passado.
3. **Modelos:** regressão logística, random forest e gradient boosting, com IC por bootstrap e calibração.
4. **Superfície de risco 3D** (dependência parcial) e importância por família de exames.
5. **Incerteza:** desvio entre 40 modelos e predição conformal com cobertura por grupo.
6. **Robustez:** desempenho por janela de tempo e por subgrupo (idade, sexo, hipertensão, imunossupressão).

| Painel da coorte | Superfície de risco |
|---|---|
| ![Painel com os números da coorte](docs/img/01_painel_coorte.png) | ![Superfície 3D de risco por idade e linfócitos](docs/img/07_superficie_risco.png) |

Vídeos em MP4: [trajetórias 3D](docs/media/trajetorias.mp4) · [nuvem de incerteza](docs/media/incerteza.mp4)

Os 11 gráficos são HTML interativos que rodam dentro do Jupyter. O GitHub não executa JavaScript na prévia do notebook, então para interagir rode o notebook ou abra os arquivos de [`notebooks/figs/p02/`](notebooks/figs/p02) no navegador.

## Como rodar

```bash
pip install -r requirements.txt
jupyter notebook notebooks/02_dinamica_clinica_sinais_incerteza.ipynb
```

O notebook baixa o dataset com `kagglehub`, o que exige uma conta no Kaggle. Sem os dados, ele roda com uma coorte sintética. O notebook já vem executado, então dá para ler sem rodar.

## Limitações

- Um hospital só, no início da pandemia (2020). O modelo não foi validado em outra população.
- 385 pacientes: os intervalos de confiança são largos, e subgrupos como hipertensos (n = 68) têm AUROC instável.
- As janelas de tempo são as do dataset original. O horário exato de cada exame não está disponível.
- As variáveis vêm já normalizadas e anonimizadas pelo hospital, o que limita a leitura clínica de cada uma.

## Dados

**Sírio-Libanês · COVID-19 ICU admission** (2020), via [Kaggle](https://www.kaggle.com/datasets/S%C3%ADrio-Libanes/covid19). O dataset não está neste repositório.

---

Desenvolvido por **Rodrigo Miller**. Veja também o [BraTS Project](https://github.com/rodrigomillerdev/brats-brain-tumor-3d), análise 3D de tumor cerebral.
