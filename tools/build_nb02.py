"""Gera notebooks/02_dinamica_clinica_sinais_incerteza.ipynb.

Como no Notebook 1, o notebook é uma lista de pares (markdown, código) mantida aqui para o diff no
git ser legível. Rode:  python tools/build_nb02.py

Os widgets interativos são documentos HTML completos (Tailwind 4, GSAP, Motion, Lenis, Three.js,
Lucide) embutidos em <iframe srcdoc>, para que o CSS deles não vaze para a interface do Jupyter.
"""
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "notebooks" / "02_dinamica_clinica_sinais_incerteza.ipynb"

celulas: list[tuple[str, str]] = []


def md(texto: str) -> None:
    celulas.append(("md", texto.strip("\n")))


def code(texto: str) -> None:
    celulas.append(("code", texto.strip("\n")))


# =============================================================================================
md(r"""
# Projeto 2 — Dinâmica clínica da COVID-19: sinais, ausências e incerteza

**Portfólio BioMed Visão · Notebook 02/07**

Pacientes internados com COVID-19 no **Hospital Sírio-Libanês (São Paulo)**, acompanhados em
5 janelas de tempo a partir da admissão. A pergunta clínica é a de qualquer pronto-socorro em 2020:

> **Com o que sabemos nas primeiras 2 horas, quem vai precisar de UTI?**

Prever isso é a parte fácil. O notebook se concentra em três armadilhas que tornam esses modelos
enganosos, e mostra cada uma com dados:

| Armadilha | O que acontece | Onde |
|---|---|---|
| **Vazamento temporal** | a receita de imputação sugerida no Kaggle copia exames do *futuro* para a admissão | §7 |
| **Ausência informativa?** | não ter o exame *pode* dizer algo sobre o paciente — aqui o sinal é fraco | §5 |
| **Confiança sem incerteza** | um "62 %" sem intervalo esconde que o modelo às vezes está chutando | §11–§12 |

**Roteiro**

1. Ambiente · 2. Kit de widgets · 3. Fonte de dados · 4. Painel da coorte · 5. Anatomia das colunas e
ausências · 6. Definição da tarefa · 7. Vazamento temporal · 8. Dinâmica dos sinais vitais ·
9. Trajetórias 3D · 10. Modelos e calibração · 11. O que o modelo usa · 12. Incerteza (ensemble e
predição conformal) · 13. Curva de decisão · 14. Robustez (subgrupos e horizonte) · 15. Explorador de
pacientes · 16. Limitações e vieses · 17. Exportação para o site

**Stack:** pandas · scikit-learn · SciPy · widgets em HTML com **Tailwind CSS 4**, **GSAP +
ScrollTrigger**, **Motion**, **Lenis**, **Three.js** e ícones **Lucide**.

> Os gráficos interativos carregam bibliotecas de CDN (jsDelivr) e fontes do Google Fonts: precisam de
> internet. Se um widget aparecer em branco, o notebook pode estar como "não confiável" — use
> *File → Trust Notebook* (ou rode a célula de novo, o que já o torna confiável). Cada widget também é
> salvo como `.html` em `notebooks/figs/p02/` e abre direto no navegador.
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 1. Ambiente

**O que faz:** importa as bibliotecas, fixa a semente e define as pastas de saída.

**Por que:** a semente fixa deixa validação cruzada, bootstrap e predição conformal reproduzíveis — rode
duas vezes e os números são os mesmos. As pastas ficam relativas à raiz do projeto (a pasta que tem
`web/`), então o notebook funciona de onde quer que o Jupyter tenha sido aberto.

**Resultado esperado:** uma linha com as versões e os caminhos.
""")
code(r"""
from __future__ import annotations

import html
import json
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import partial_dependence
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from IPython.display import HTML, Markdown, display

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

SEED = 42
rng = np.random.default_rng(SEED)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

# Raiz do projeto: sobe a partir da pasta atual até achar `web/`
RAIZ = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "web").is_dir()), Path.cwd())
DIR_FIGS = RAIZ / "notebooks" / "figs" / "p02"        # widgets .html avulsos
DIR_EXPORT = RAIZ / "web" / "public" / "data" / "p02"  # JSON consumido pelo site
for pasta in (DIR_FIGS, DIR_EXPORT):
    pasta.mkdir(parents=True, exist_ok=True)

print(f"numpy {np.__version__} · pandas {pd.__version__} · scikit-learn {sklearn.__version__} · scipy {scipy.__version__}")
print(f"raiz do projeto: {RAIZ.name}/")
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 2. Kit de widgets interativos

**O que faz:** define `widget(...)`, que monta um documento HTML completo e o mostra na célula. Todo
gráfico interativo do notebook passa por aqui. O documento carrega:

| Biblioteca | Papel nos widgets |
|---|---|
| **Tailwind CSS 4** (build de navegador) | layout em *bento*, cantos `rounded-3xl`, tokens de cor do portfólio |
| **GSAP + ScrollTrigger** | contadores, desenho de curvas, revelação de texto, transições 3D |
| **Motion** | microinterações com mola: botões, controles segmentados, pílulas |
| **Lenis** | rolagem suave dentro dos painéis longos |
| **Three.js** | cenas 3D com órbita, *hover* por *raycasting* e animação |
| **Lucide** | ícones de traço fino, sem emoji |
| Plus Jakarta Sans + JetBrains Mono | tipografia do site, números em `tabular-nums` |

**Por que um `<iframe srcdoc>`:** o Tailwind reescreve estilos de base da página. Dentro de um
iframe, ele não altera a interface do Jupyter, e cada widget roda isolado (`sandbox="allow-scripts"`: o
widget não acessa o notebook, os cookies nem o kernel). Os dados entram como JSON no próprio documento,
então nada depende do kernel depois de renderizado.

**Duas proteções de usabilidade** que todo widget herda:
- *Zoom* 3D só arma depois de um clique na cena, e a rolagem com o mouse fora dela continua rolando o
  notebook.
- Painéis com Lenis devolvem a rolagem ao notebook quando chegam ao fim.

**Resultado esperado:** nenhuma saída — só as definições.
""")
code(r'''
# Versões fixas: o widget renderiza igual hoje e daqui a um ano.
CDN = {
    "tailwind": "https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4.3.5",
    "gsap": "https://cdn.jsdelivr.net/npm/gsap@3.15.1/dist/gsap.min.js",
    "scrolltrigger": "https://cdn.jsdelivr.net/npm/gsap@3.15.1/dist/ScrollTrigger.min.js",
    "lenis": "https://cdn.jsdelivr.net/npm/lenis@1.3.30/dist/lenis.min.js",
    "motion": "https://cdn.jsdelivr.net/npm/motion@15.0.3/dist/motion.js",
    "lucide": "https://cdn.jsdelivr.net/npm/lucide@1.92.0/dist/umd/lucide.min.js",
    "three": "https://cdn.jsdelivr.net/npm/three@0.187.0/build/three.module.js",
    "three_addons": "https://cdn.jsdelivr.net/npm/three@0.187.0/examples/jsm/",
    "fontes": "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400..600&family=Plus+Jakarta+Sans:wght@400..800&display=swap",
}

# Paleta: tokens do site (tinta, osso, sinal) + cores categóricas validadas para daltonismo
# (azul = nunca foi para a UTI, laranja = foi para a UTI, verde = terceiro modelo).
COR = {"alta": "#338ced", "uti": "#e76624", "verde": "#00a888", "ambar": "#d28e05", "violeta": "#9887ef",
       "sinal": "#8ef0c8", "coral": "#ff7a59"}

_CABECA = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITULO__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="__FONTES__">
<script src="__TAILWIND__"></script>
<style type="text/tailwindcss">
  @theme {
    --font-sans: "Plus Jakarta Sans", ui-sans-serif, system-ui, sans-serif;
    --font-mono: "JetBrains Mono", ui-monospace, monospace;
    --color-ink-950: #07090b; --color-ink-900: #0c0f12; --color-ink-800: #141920;
    --color-bone-50: #f3f1ea; --color-bone-100: #e4e1d8; --color-bone-200: #cfccc2;
    --color-bone-300: #b3b0a6; --color-bone-400: #8f8c83; --color-bone-500: #6f6c65;
    --color-signal: #8ef0c8; --color-coral: #ff7a59; --color-line: rgb(255 255 255 / 0.08);
    --color-alta: #338ced; --color-uti: #e76624; --color-verde: #00a888;
  }
  @layer base {
    html { background: var(--color-ink-950); color: var(--color-bone-100); color-scheme: dark;
           -webkit-font-smoothing: antialiased; font-family: var(--font-sans); }
    ::selection { background: rgb(142 240 200 / 0.3); }
  }
  @utility card { @apply rounded-3xl border border-line bg-white/[0.025]; }
  @utility eyebrow { @apply font-mono text-[10px] uppercase tracking-[0.18em] text-bone-500; }
  .lenis.lenis-smooth { scroll-behavior: auto !important; }
  input[type=range] { accent-color: var(--color-signal); }
</style>
<script src="__GSAP__"></script>
<script src="__SCROLLTRIGGER__"></script>
<script src="__LENIS__"></script>
<script src="__MOTION__"></script>
<script src="__LUCIDE__"></script>
<script type="importmap">{"imports": {"three": "__THREE__", "three/addons/": "__THREE_ADDONS__"}}</script>
</head>
"""

# JavaScript comum a todos os widgets. Fica num módulo ES para poder importar o Three.js quando preciso.
_KIT_JS = r"""
const D = JSON.parse(document.getElementById("dados").textContent);
const REDUZIR = matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const fmt = (v, d = 0) => Number(v).toLocaleString("pt-BR", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (v, d = 1) => fmt(v * 100, d) + "%";
const COR = __COR__;
gsap.registerPlugin(ScrollTrigger);
const icones = () => lucide.createIcons({ attrs: { "stroke-width": 1.75 } });

/** Contador animado (GSAP) com números em pt-BR. */
function contar(el, alvo, casas = 0, sufixo = "", duracao = 1.4) {
  const o = { v: 0 };
  gsap.to(o, { v: alvo, duration: REDUZIR ? 0 : duracao, ease: "expo.out",
               onUpdate: () => (el.textContent = fmt(o.v, casas) + sufixo) });
}
/** Entrada em cascata dos elementos marcados com data-revelar. */
function revelar(raiz = document) {
  gsap.from($$("[data-revelar]", raiz), { y: 18, opacity: 0, duration: REDUZIR ? 0 : 0.7, ease: "expo.out", stagger: 0.05 });
}

/* Tooltip único, reaproveitado por todos os gráficos */
const _tip = document.createElement("div");
_tip.className = "pointer-events-none fixed z-50 max-w-72 rounded-2xl border border-line bg-ink-900/95 px-3 py-2 text-xs leading-relaxed text-bone-100 shadow-2xl backdrop-blur-xl";
_tip.style.opacity = 0;
document.body.append(_tip);
function dica(conteudo, x, y) {
  if (!conteudo) { _tip.style.opacity = 0; return; }
  _tip.innerHTML = conteudo; _tip.style.opacity = 1;
  const r = _tip.getBoundingClientRect();
  _tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - r.width - 8)) + "px";
  _tip.style.top = (y + 16 + r.height > innerHeight ? y - r.height - 10 : y + 16) + "px";
}
const bolinha = (cor) => `<span style="display:inline-block;width:8px;height:8px;border-radius:9px;background:${cor};margin-right:6px"></span>`;

/** Controle segmentado com a pílula ativa deslizando em mola (Motion). */
function segmentado(host, opcoes, inicial, aoMudar) {
  host.className = "relative inline-flex rounded-full border border-line bg-white/[0.03] p-1";
  const pilula = document.createElement("span");
  pilula.className = "absolute top-1 bottom-1 rounded-full bg-bone-50";
  host.append(pilula);
  const botoes = opcoes.map(([valor, rotulo]) => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = rotulo; b.dataset.valor = valor;
    b.className = "relative z-10 rounded-full px-3.5 py-1.5 text-xs font-medium outline-none transition-colors duration-150 focus-visible:ring-2 focus-visible:ring-signal/70";
    b.addEventListener("click", () => escolher(valor));
    host.append(b);
    return b;
  });
  function escolher(valor, instantaneo = false) {
    botoes.forEach((b) => {
      const ativo = b.dataset.valor === String(valor);
      b.classList.toggle("text-ink-950", ativo);
      b.classList.toggle("text-bone-300", !ativo);
      b.setAttribute("aria-pressed", ativo);
      if (ativo) {
        const alvo = { x: b.offsetLeft - 4, width: b.offsetWidth };
        if (instantaneo || REDUZIR) { pilula.style.transform = `translateX(${alvo.x}px)`; pilula.style.width = alvo.width + "px"; }
        else Motion.animate(pilula, alvo, { type: "spring", stiffness: 520, damping: 40 });
        pilula.style.left = "4px";
      }
    });
    aoMudar?.(valor);
  }
  requestAnimationFrame(() => escolher(inicial, true));
  return escolher;
}

/** Lenis num painel com rolagem própria; nas pontas, a rolagem volta para o notebook. */
function lenisLocal(wrapper, content) {
  const lenis = new Lenis({ wrapper, content, autoRaf: false, smoothWheel: true, lerp: 0.12 });
  lenis.on("scroll", ScrollTrigger.update);
  gsap.ticker.add((t) => lenis.raf(t * 1000));
  gsap.ticker.lagSmoothing(0);
  addEventListener("wheel", (e) => {
    if (!wrapper.contains(e.target)) return;
    const topo = wrapper.scrollTop <= 0 && e.deltaY < 0;
    const fim = wrapper.scrollTop + wrapper.clientHeight >= wrapper.scrollHeight - 1 && e.deltaY > 0;
    if (topo || fim) e.stopImmediatePropagation();   // Lenis não vê o evento → o navegador encadeia a rolagem
  }, { capture: true, passive: true });
  return lenis;
}

/* Microinteração: todo botão "afunda" 4 % ao ser pressionado e volta com mola. */
addEventListener("pointerdown", (e) => {
  const b = e.target.closest("button");
  if (!b || REDUZIR) return;
  Motion.animate(b, { scale: 0.96 }, { duration: 0.08 }).finished.then(() =>
    Motion.animate(b, { scale: 1 }, { type: "spring", stiffness: 600, damping: 22 }));
});

/* Utilidades de SVG para os gráficos 2D */
const NS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs = {}, pai) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  pai?.append(el);
  return el;
}
const escala = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
/** Desenha a curva com o traço "correndo" (GSAP sobre stroke-dashoffset). */
function desenhar(path, duracao = 1.1, atraso = 0) {
  const L = path.getTotalLength();
  path.style.strokeDasharray = L; path.style.strokeDashoffset = REDUZIR ? 0 : L;
  gsap.to(path.style, { strokeDashoffset: 0, duration: REDUZIR ? 0 : duracao, delay: atraso, ease: "power3.inOut",
                        onComplete: () => { path.style.strokeDasharray = "none"; } });
}
"""

# Parte 3D do kit: só entra nos widgets que pedem three=True.
_KIT_3D = r"""
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

/** Cena padrão: câmera em órbita, luz suave, loop pausado fora da tela, zoom só depois de um clique. */
function cena3D(host, { posicao = [3.2, 2.2, 3.6], alvo = [0, 0, 0], fov = 38 } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  host.append(renderer.domElement);
  renderer.domElement.className = "block h-full w-full cursor-grab active:cursor-grabbing";
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(fov, 1, 0.01, 100);
  camera.position.set(...posicao);
  scene.add(new THREE.AmbientLight(0xffffff, 0.75));
  const luz = new THREE.DirectionalLight(0xffffff, 1.6); luz.position.set(3, 5, 4); scene.add(luz);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(...alvo); controls.enableDamping = true; controls.dampingFactor = 0.08;
  controls.enableZoom = false;   // ver kit: zoom arma após clique
  renderer.domElement.addEventListener("pointerdown", () => (controls.enableZoom = true));
  renderer.domElement.addEventListener("pointerleave", () => (controls.enableZoom = false));
  const ajustar = () => {
    const { clientWidth: w, clientHeight: h } = host;
    if (!w || !h) return;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  };
  new ResizeObserver(ajustar).observe(host); ajustar();
  let visivel = true;
  new IntersectionObserver(([e]) => (visivel = e.isIntersecting)).observe(host);
  const aCadaQuadro = [];
  renderer.setAnimationLoop((t) => {
    if (!visivel) return;
    controls.update();
    aCadaQuadro.forEach((f) => f(t));
    renderer.render(scene, camera);
  });
  return { THREE, renderer, scene, camera, controls, aCadaQuadro };
}

/** Hover por raycasting; `aoPassar(objeto, índice, evento)` recebe null quando sai. */
function passarMouse({ renderer, camera }, objetos, aoPassar, limiarPontos = 0.04) {
  const ray = new THREE.Raycaster(); ray.params.Points.threshold = limiarPontos;
  const p = new THREE.Vector2();
  renderer.domElement.addEventListener("pointermove", (e) => {
    const r = renderer.domElement.getBoundingClientRect();
    p.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(p, camera);
    const hit = ray.intersectObjects(objetos, false)[0];
    aoPassar(hit ? hit.object : null, hit ? (hit.instanceId ?? hit.index) : null, e, hit);
  });
  renderer.domElement.addEventListener("pointerleave", (e) => aoPassar(null, null, e, null));
}

/** Rótulo de texto como sprite (eixos 3D). */
function rotulo3D(texto, { cor = "#b3b0a6", tamanho = 0.1, negrito = false } = {}) {
  const c = document.createElement("canvas"), ctx = c.getContext("2d");
  const fonte = `${negrito ? 700 : 500} 44px "Plus Jakarta Sans", sans-serif`;
  ctx.font = fonte; const w = Math.ceil(ctx.measureText(texto).width) + 24;
  c.width = w; c.height = 64; ctx.font = fonte; ctx.fillStyle = cor; ctx.textBaseline = "middle"; ctx.fillText(texto, 12, 33);
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 4;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }));
  s.scale.set((tamanho * w) / 64, tamanho, 1);
  return s;
}
"""


def _json_seguro(obj) -> str:
    """JSON que pode ir dentro de <script>: sem NaN e sem '</' (que fecharia a tag)."""
    def limpar(v):
        if isinstance(v, float) and not np.isfinite(v):
            return None
        if isinstance(v, (np.floating,)):
            return None if not np.isfinite(v) else round(float(v), 5)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.ndarray):
            return [limpar(x) for x in v.tolist()]
        if isinstance(v, dict):
            return {str(k): limpar(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [limpar(x) for x in v]
        if isinstance(v, float):
            return round(v, 5)
        return v
    return json.dumps(limpar(obj), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def widget(nome: str, corpo: str, script: str, dados: dict, altura: int = 560, three: bool = False,
           titulo: str | None = None) -> None:
    """Monta o HTML do widget, grava `figs/p02/<nome>.html` e o mostra num iframe isolado."""
    cabeca = _CABECA
    for chave, valor in {"__TITULO__": html.escape(titulo or nome), "__FONTES__": CDN["fontes"],
                         "__TAILWIND__": CDN["tailwind"], "__GSAP__": CDN["gsap"],
                         "__SCROLLTRIGGER__": CDN["scrolltrigger"], "__LENIS__": CDN["lenis"],
                         "__MOTION__": CDN["motion"], "__LUCIDE__": CDN["lucide"], "__THREE__": CDN["three"],
                         "__THREE_ADDONS__": CDN["three_addons"]}.items():
        cabeca = cabeca.replace(chave, valor)
    modulo = (_KIT_3D if three else "") + _KIT_JS.replace("__COR__", json.dumps(COR)) + script
    documento = (cabeca + '<body class="min-h-screen bg-ink-950 p-4 antialiased sm:p-5">\n' + corpo
                 + f'\n<script id="dados" type="application/json">{_json_seguro(dados)}</script>\n'
                 + f'<script type="module">\n{modulo}\n</script>\n</body>\n</html>\n')
    arquivo = DIR_FIGS / f"{nome}.html"
    arquivo.write_text(documento, encoding="utf-8")
    display(HTML(
        f'<iframe title="{html.escape(titulo or nome)}" srcdoc="{html.escape(documento, quote=True)}" '
        f'style="width:100%;height:{altura}px;border:0;border-radius:24px;background:#07090b;display:block" '
        f'sandbox="allow-scripts allow-downloads" loading="lazy"></iframe>'
    ))
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 3. Fonte de dados

**Dataset:** [COVID-19 — Clinical Data to assess diagnosis (Sírio-Libanês)](https://www.kaggle.com/datasets/S%C3%ADrio-Libanes/covid19),
publicado pelo Hospital Sírio-Libanês em 2020. São **385 internações** (uma por paciente) e
**231 colunas**: demografia, comorbidades agrupadas, **36 exames laboratoriais**, **6 sinais vitais** e o
rótulo `ICU` (UTI).

Cada internação vira **5 linhas**, uma por **janela de tempo** desde a admissão: `0-2`, `2-4`, `4-6`,
`6-12` e `ABOVE_12` horas. Em cada janela os autores agregaram as medidas (média, mediana, mínimo,
máximo, diferença) e **normalizaram tudo para [−1, 1]**. Por isso não há unidades clínicas: um valor de
frequência cardíaca de 0,2 significa "acima do meio da faixa observada", não "0,2 bpm".

**O que faz:** procura o `.xlsx` nesta ordem:

1. `CAMINHO_XLSX` — se você apontar um arquivo;
2. **cache do `kagglehub`** (`~/.cache/kagglehub/datasets/Sírio-Libanes/covid19/...`), onde a célula
   `kagglehub.dataset_download("Sírio-Libanes/covid19")` que você rodou deixou o arquivo;
3. `kagglehub.dataset_download(...)` — baixa (≈ 1 MB);
4. **coorte sintética** com o mesmo esquema de colunas — só para o notebook rodar sem internet. Os
   números dela **não** são resultados clínicos.

**Resultado esperado:** `bruto` com 1925 linhas × 231 colunas e a fonte descrita em `FONTE`.
""")
code(r'''
# ===== Configuração da fonte (edite aqui) ==================================
KAGGLE_ID = "Sírio-Libanes/covid19"
ARQUIVO = "Kaggle_Sirio_Libanes_ICU_Prediction.xlsx"
CAMINHO_XLSX: str | None = os.environ.get("P02_XLSX")
USAR_KAGGLE = os.environ.get("P02_USAR_KAGGLE", "1") == "1"   # "0" força a coorte sintética

ID, JAN, ALVO = "PATIENT_VISIT_IDENTIFIER", "WINDOW", "ICU"
JANELAS = ["0-2", "2-4", "4-6", "6-12", "ABOVE_12"]
ROTULO_JANELA = {"0-2": "0–2 h", "2-4": "2–4 h", "4-6": "4–6 h", "6-12": "6–12 h", "ABOVE_12": "> 12 h"}

# Famílias clínicas dos 42 analitos (36 exames + 6 sinais vitais)
FAMILIAS = {
    "Sinais vitais": ["BLOODPRESSURE_DIASTOLIC", "BLOODPRESSURE_SISTOLIC", "HEART_RATE", "RESPIRATORY_RATE",
                      "TEMPERATURE", "OXYGEN_SATURATION"],
    "Gasometria arterial": ["BE_ARTERIAL", "BIC_ARTERIAL", "P02_ARTERIAL", "PC02_ARTERIAL", "PH_ARTERIAL", "SAT02_ARTERIAL"],
    "Gasometria venosa": ["BE_VENOUS", "BIC_VENOUS", "P02_VENOUS", "PC02_VENOUS", "PH_VENOUS", "SAT02_VENOUS"],
    "Hemograma": ["HEMATOCRITE", "HEMOGLOBIN", "LEUKOCYTES", "LINFOCITOS", "NEUTROPHILES", "PLATELETS", "BLAST"],
    "Bioquímica e rim": ["CREATININ", "UREA", "SODIUM", "POTASSIUM", "CALCIUM", "GLUCOSE", "ALBUMIN"],
    "Fígado": ["BILLIRUBIN", "TGO", "TGP", "GGT", "FFA"],
    "Coagulação": ["INR", "TTPA", "DIMER"],
    "Inflamação e perfusão": ["PCR", "LACTATE"],
}
VITAIS = FAMILIAS["Sinais vitais"]
EXAMES = [a for f, lista in FAMILIAS.items() if f != "Sinais vitais" for a in lista]
DEMOGRAFIA = ["AGE_ABOVE65", "AGE_PERCENTIL", "GENDER", *[f"DISEASE GROUPING {i}" for i in range(1, 7)],
              "HTN", "IMMUNOCOMPROMISED", "OTHER"]


def gerar_sintetico(seed: int = SEED) -> pd.DataFrame:
    """Coorte sintética com o esquema do Sírio-Libanês (fallback sem internet).

    Uma gravidade latente por paciente puxa exames, sinais e o momento de entrada na UTI; a ausência de
    exames depende da gravidade (MNAR), como no dado real. Serve para o notebook rodar, não para concluir.
    """
    g = np.random.default_rng(seed)
    n = 385
    gravidade = g.normal(0, 1, n)
    idade = np.clip(np.round(4.5 + 1.6 * gravidade * 0.6 + g.normal(0, 2.3, n)), 0, 9).astype(int)
    perigo = 1 / (1 + np.exp(-(1.1 * gravidade + 0.25 * (idade - 4.5))))
    entra = np.where(g.random(n) < perigo, g.choice(5, n, p=[0.17, 0.14, 0.2, 0.16, 0.33]), 99)
    cargas = {a: g.normal(0, 0.5) for a in VITAIS + EXAMES}
    linhas = []
    for i in range(n):
        base = {ID: i, "AGE_ABOVE65": int(idade[i] >= 7),
                "AGE_PERCENTIL": "Above 90th" if idade[i] == 9 else f"{(idade[i] + 1) * 10}th",
                "GENDER": int(g.random() < 0.4)}
        for c in DEMOGRAFIA[3:]:
            base[c] = float(g.random() < 0.1 + 0.08 * (gravidade[i] > 0))
        for k, janela in enumerate(JANELAS):
            linha = dict(base, **{JAN: janela, ALVO: int(k >= entra[i])})
            piora = gravidade[i] + 0.25 * k * (entra[i] < 99)
            tem_exame = g.random() < (0.35 + 0.15 * np.tanh(piora) if k < 4 else 0.97)
            tem_vital = g.random() < [0.35, 0.5, 0.6, 0.9, 1.0][k]
            for a in VITAIS + EXAMES:
                visto = tem_vital if a in VITAIS else tem_exame
                v = float(np.clip(cargas[a] * piora * 0.4 + g.normal(0, 0.25), -1, 1)) if visto else np.nan
                sufixos = ["MEAN", "MEDIAN", "MIN", "MAX", "DIFF", "DIFF_REL"] if a in VITAIS else ["MEDIAN", "MEAN", "MIN", "MAX", "DIFF"]
                for s in sufixos:
                    if not visto:
                        linha[f"{a}_{s}"] = np.nan
                    elif s.startswith("DIFF"):
                        linha[f"{a}_{s}"] = -1.0 if a not in VITAIS else float(np.clip(g.normal(-0.9, 0.1), -1, 1))
                    else:
                        linha[f"{a}_{s}"] = float(np.clip(v + (g.normal(0, 0.05) if a in VITAIS else 0), -1, 1))
            linhas.append(linha)
    return pd.DataFrame(linhas)


def localizar_xlsx() -> tuple[Path | None, str]:
    """Devolve (caminho, origem) — ou (None, motivo) se for preciso cair no sintético."""
    if CAMINHO_XLSX and Path(CAMINHO_XLSX).is_file():
        return Path(CAMINHO_XLSX), "arquivo local"
    if not USAR_KAGGLE:
        return None, "P02_USAR_KAGGLE=0"
    cache = Path.home() / ".cache" / "kagglehub" / "datasets" / KAGGLE_ID / "versions"
    achados = sorted(cache.glob(f"*/{ARQUIVO}"), key=lambda p: int(p.parent.name) if p.parent.name.isdigit() else 0)
    if achados:
        return achados[-1], f"cache kagglehub (versão {achados[-1].parent.name})"
    try:
        import kagglehub
        pasta = Path(kagglehub.dataset_download(KAGGLE_ID))
        alvo = next(pasta.rglob(ARQUIVO))
        return alvo, "kagglehub (download agora)"
    except Exception as erro:  # sem credencial, sem internet, sem pacote…
        return None, f"kagglehub indisponível: {type(erro).__name__}"


caminho, origem = localizar_xlsx()
if caminho is not None:
    bruto = pd.read_excel(caminho)
    FONTE = f"Sírio-Libanês · {ARQUIVO} ({origem})"
    SINTETICO = False
else:
    print(f"[fallback] {origem} → coorte sintética (seed={SEED}). Os números abaixo NÃO são clínicos.")
    bruto = gerar_sintetico()
    FONTE = f"Coorte sintética com o esquema do Sírio-Libanês (seed={SEED})"
    SINTETICO = True

# Ordem temporal explícita das janelas (a ordem alfabética coincide, mas não contamos com isso)
bruto[JAN] = pd.Categorical(bruto[JAN], categories=JANELAS, ordered=True)
bruto = bruto.sort_values([ID, JAN]).reset_index(drop=True)
bruto["JANELA_IDX"] = bruto[JAN].cat.codes.astype(int)
# Faixa etária "10th" … "Above 90th" → número (10 … 95) para os modelos
bruto["IDADE_PCT"] = (bruto["AGE_PERCENTIL"].astype(str).str.extract(r"(\d+)", expand=False).astype(float)
                      + bruto["AGE_PERCENTIL"].astype(str).str.contains("Above") * 5)

print(FONTE)
print(f"{len(bruto)} linhas × {bruto.shape[1] - 2} colunas originais · {bruto[ID].nunique()} pacientes · "
      f"{bruto.isna().mean().mean():.1%} das células vazias")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 4. Painel da coorte

**O que faz:** resume a coorte num painel interativo. O painel tem contadores animados com GSAP, a curva
de entrada na UTI janela a janela e o roteiro do notebook num painel com rolagem suave (Lenis), com
revelação por ScrollTrigger.

**Por que:** antes de modelar, é preciso saber o tamanho do problema: quantos pacientes, quanto falta
e **quando** a UTI acontece. Só 8 % dos pacientes estão na UTI nas primeiras 2 h, contra 51 % ao final:
mais de 80 % de quem vai para a UTI ainda está fora dela na admissão. Esse intervalo é a janela útil de um alerta precoce.

**Resultado esperado:** um *bento* com seis números (385 internações, 50 % de células vazias, 51 % de UTI), a curva de
UTI acumulada (8 % → 15 % → 26 % → 34 % → 51 %) e o roteiro rolável.
""")
code(r'''
pacientes = bruto.groupby(ID)
uti_em = bruto.groupby(JAN, observed=True)[ALVO].mean()               # % já na UTI em cada janela
foi_uti = pacientes[ALVO].max()                                        # desfecho por paciente
primeira = bruto[bruto[ALVO] == 1].groupby(ID)["JANELA_IDX"].min()     # janela de entrada na UTI
entrada = primeira.value_counts().reindex(range(5), fill_value=0)

resumo_coorte = {
    "fonte": FONTE, "sintetico": SINTETICO,
    "pacientes": int(bruto[ID].nunique()), "linhas": int(len(bruto)), "colunas": int(bruto.shape[1] - 2),
    "ausente": float(bruto.drop(columns=["JANELA_IDX", "IDADE_PCT"]).isna().mean().mean()),
    "uti": float(foi_uti.mean()),
    "janelas": [ROTULO_JANELA[j] for j in JANELAS],
    "uti_acumulada": [float(uti_em[j]) for j in JANELAS],
    "entradas": [int(v) for v in entrada.values],
    "idade65": float(pacientes["AGE_ABOVE65"].first().mean()),
}
display(pd.DataFrame({"já na UTI (%)": (uti_em.to_numpy() * 100).round(1), "entradas nesta janela": entrada.values},
                     index=[ROTULO_JANELA[j] for j in JANELAS]))

corpo = r"""
<div class="grid gap-3 lg:grid-cols-12">
  <section class="card relative overflow-hidden p-6 lg:col-span-7" data-revelar>
    <div class="pointer-events-none absolute -top-24 -right-20 size-72 rounded-full bg-signal/10 blur-3xl"></div>
    <p class="eyebrow flex items-center gap-2"><i data-lucide="hospital" class="size-3.5"></i> Notebook 02 · Sírio-Libanês</p>
    <h1 class="mt-3 max-w-xl text-[clamp(1.6rem,3.4vw,2.4rem)] font-semibold leading-[1.05] tracking-[-0.03em] text-bone-50">
      Quem vai precisar de UTI — <span class="text-signal">e quanto confiar</span> na resposta.</h1>
    <p id="fonte" class="mt-3 font-mono text-[11px] text-bone-500"></p>
    <div class="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-3">
      <div class="rounded-2xl border border-line p-4"><i data-lucide="users" class="size-4 text-bone-400"></i>
        <p class="mt-3 font-mono text-2xl tabular-nums text-bone-50" data-contar="pacientes">0</p><p class="text-xs text-bone-400">internações</p></div>
      <div class="rounded-2xl border border-line p-4"><i data-lucide="clock-3" class="size-4 text-bone-400"></i>
        <p class="mt-3 font-mono text-2xl tabular-nums text-bone-50" data-contar="linhas">0</p><p class="text-xs text-bone-400">registros (5 janelas)</p></div>
      <div class="rounded-2xl border border-line p-4"><i data-lucide="columns-3" class="size-4 text-bone-400"></i>
        <p class="mt-3 font-mono text-2xl tabular-nums text-bone-50" data-contar="colunas">0</p><p class="text-xs text-bone-400">colunas brutas</p></div>
      <div class="rounded-2xl border border-line p-4"><i data-lucide="circle-dashed" class="size-4 text-bone-400"></i>
        <p class="mt-3 font-mono text-2xl tabular-nums text-bone-50" data-contar="ausente" data-pct>0</p><p class="text-xs text-bone-400">células vazias</p></div>
      <div class="rounded-2xl border border-uti/40 bg-uti/[0.06] p-4"><i data-lucide="bed-double" class="size-4 text-uti"></i>
        <p class="mt-3 font-mono text-2xl tabular-nums text-bone-50" data-contar="uti" data-pct>0</p><p class="text-xs text-bone-400">foram para a UTI</p></div>
      <div class="rounded-2xl border border-line p-4"><i data-lucide="user-round" class="size-4 text-bone-400"></i>
        <p class="mt-3 font-mono text-2xl tabular-nums text-bone-50" data-contar="idade65" data-pct>0</p><p class="text-xs text-bone-400">acima de 65 anos</p></div>
    </div>
  </section>

  <section class="card p-6 lg:col-span-5" data-revelar>
    <p class="eyebrow flex items-center gap-2"><i data-lucide="trending-up" class="size-3.5"></i> Já na UTI, por janela</p>
    <svg id="curva" class="mt-4 h-56 w-full overflow-visible" viewBox="0 0 420 220" role="img" aria-label="Porcentagem acumulada de pacientes na UTI por janela"></svg>
    <p class="mt-2 text-xs leading-relaxed text-bone-400">Barras: quantos <span class="text-uti">entram</span> na UTI em cada janela.
      Linha: total acumulado. Passe o mouse para ver os números.</p>
  </section>

  <section class="card lg:col-span-12" data-revelar>
    <div class="flex items-center justify-between border-b border-line px-6 py-4">
      <p class="eyebrow flex items-center gap-2"><i data-lucide="map" class="size-3.5"></i> Roteiro · role dentro do painel</p>
      <span class="font-mono text-[11px] text-bone-500" id="progresso">0%</span>
    </div>
    <div id="rolagem" class="relative h-64 overflow-y-auto overscroll-contain">
      <ol id="roteiro" class="space-y-3 p-6"></ol>
    </div>
  </section>
</div>
"""

script = r"""
$("#fonte").textContent = D.fonte + (D.sintetico ? " — dados sintéticos" : "");
$$("[data-contar]").forEach((el) => {
  const v = D[el.dataset.contar];
  "pct" in el.dataset ? contar(el, v * 100, 1, "%") : contar(el, v);
});

/* Curva de UTI acumulada + barras de entrada */
const svg = $("#curva"), W = 420, H = 220, m = { l: 34, r: 12, t: 10, b: 28 };
const x = (i) => m.l + (i + 0.5) * ((W - m.l - m.r) / D.janelas.length);
const y = escala(0, 0.6, H - m.b, m.t);
const maxE = Math.max(...D.entradas);
const yb = escala(0, maxE * 2.2, H - m.b, m.t);
[0, 0.2, 0.4, 0.6].forEach((t) => {
  svgEl("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: "rgba(255,255,255,.06)" }, svg);
  svgEl("text", { x: m.l - 8, y: y(t) + 3, "text-anchor": "end", class: "fill-bone-500 font-mono text-[9px]" }, svg).textContent = pct(t, 0);
});
const barras = D.entradas.map((e, i) => {
  const r = svgEl("rect", { x: x(i) - 14, width: 28, y: H - m.b, height: 0, rx: 4, fill: COR.uti, opacity: 0.35 }, svg);
  gsap.to(r, { attr: { y: yb(e), height: H - m.b - yb(e) }, duration: REDUZIR ? 0 : 0.9, delay: 0.25 + i * 0.07, ease: "expo.out" });
  return r;
});
const linha = svgEl("path", { d: D.uti_acumulada.map((v, i) => `${i ? "L" : "M"}${x(i)},${y(v)}`).join(""),
                              fill: "none", stroke: COR.uti, "stroke-width": 2, "stroke-linecap": "round" }, svg);
desenhar(linha, 1.2, 0.2);
D.uti_acumulada.forEach((v, i) => {
  const c = svgEl("circle", { cx: x(i), cy: y(v), r: 4.5, fill: "#07090b", stroke: COR.uti, "stroke-width": 2 }, svg);
  gsap.from(c, { attr: { r: 0 }, delay: 0.5 + i * 0.12, duration: 0.4, ease: "back.out(3)" });
  svgEl("text", { x: x(i), y: H - 8, "text-anchor": "middle", class: "fill-bone-400 text-[10px]" }, svg).textContent = D.janelas[i];
  // alvo de hover maior que a marca
  const alvo = svgEl("rect", { x: x(i) - 30, y: m.t, width: 60, height: H - m.b - m.t, fill: "transparent" }, svg);
  alvo.addEventListener("pointermove", (e) => {
    dica(`<b>${D.janelas[i]}</b><br>${bolinha(COR.uti)}já na UTI: <b>${pct(v)}</b><br>entradas nesta janela: <b>${D.entradas[i]}</b>`, e.clientX, e.clientY);
    Motion.animate(barras[i], { opacity: 0.7 }, { duration: 0.15 });
  });
  alvo.addEventListener("pointerleave", () => { dica(null); Motion.animate(barras[i], { opacity: 0.35 }, { duration: 0.2 }); });
});

/* Roteiro rolável com Lenis + revelação por ScrollTrigger dentro do painel */
const passos = [
  ["database", "Fonte e anatomia", "231 colunas que se reduzem a bem menos quando se tira a redundância."],
  ["circle-dashed", "Ausências", "Metade das células está vazia. O vazio diz algo sobre o paciente?"],
  ["target", "Tarefa", "Prever a UTI com os dados das primeiras 2 h, só em quem ainda não está lá."],
  ["shield-alert", "Vazamento", "A imputação para trás puxa o futuro para a admissão e infla a AUROC."],
  ["activity", "Dinâmica", "Como os sinais vitais divergem entre os grupos antes da UTI."],
  ["orbit", "Trajetórias 3D", "Cada paciente vira uma linha em um espaço de componentes principais."],
  ["brain-circuit", "Modelos", "Logística, random forest e gradient boosting, com calibração."],
  ["sigma", "Incerteza", "Ensemble por bootstrap e predição conformal: quando o modelo admite não saber."],
  ["scale", "Decisão", "Benefício líquido: o modelo ajuda mais que internar todos ou nenhum?"],
  ["users-round", "Subgrupos", "Desempenho por idade, sexo e comorbidade — e o que muda ao prever mais tarde."],
  ["search", "Explorador", "Cada paciente, janela a janela, com risco, intervalo e contribuições."],
];
$("#roteiro").innerHTML = passos.map(([icone, t, d], i) => `
  <li class="passo flex gap-4 rounded-2xl border border-line bg-white/[0.02] p-4">
    <span class="grid size-9 shrink-0 place-items-center rounded-xl bg-white/[0.05] text-signal"><i data-lucide="${icone}" class="size-4"></i></span>
    <div><p class="text-sm font-semibold text-bone-50"><span class="mr-2 font-mono text-[11px] text-bone-500">${String(i + 1).padStart(2, "0")}</span>${t}</p>
    <p class="mt-1 text-xs leading-relaxed text-bone-400">${d}</p></div></li>`).join("");
icones();
const wrapper = $("#rolagem");
lenisLocal(wrapper, $("#roteiro"));
$$(".passo").forEach((el) => gsap.from(el, { opacity: 0.15, x: -16, duration: 0.6, ease: "power2.out",
  scrollTrigger: { trigger: el, scroller: wrapper, start: "top 92%", end: "top 60%", scrub: true } }));
wrapper.addEventListener("scroll", () => {
  $("#progresso").textContent = pct(wrapper.scrollTop / (wrapper.scrollHeight - wrapper.clientHeight || 1), 0);
});
revelar();
"""
widget("01_painel_coorte", corpo, script, resumo_coorte, altura=860, titulo="Painel da coorte")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 5. Anatomia das colunas e das ausências

### 5.1 Quantas colunas existem de fato?

**O que faz:** testa, para cada um dos 42 analitos, se as versões `MEAN`, `MEDIAN`, `MIN` e `MAX` têm o
mesmo valor em toda linha. Depois remove as colunas constantes e as cópias exatas.

**Por que:** nos exames de laboratório há **uma** coleta por janela, então média = mediana = mínimo =
máximo, e o `DIFF` é constante. Manter as cópias dá ao modelo a mesma informação várias vezes, o que
infla a importância aparente dos exames e atrapalha a regularização. Nos sinais vitais há várias medidas
por janela, então as estatísticas diferem de verdade.

**Resultado esperado:** os 36 exames são redundantes (uma coluna útil por exame) e os 6 sinais vitais
não. Das 228 colunas candidatas, 36 são constantes e 108 são cópias exatas: sobram **84 atributos únicos**.
""")
code(r'''
def redundante(analito: str) -> bool:
    """True se MEAN, MEDIAN, MIN e MAX coincidem em todas as linhas com valor."""
    bloco = bruto[[f"{analito}_{s}" for s in ("MEAN", "MEDIAN", "MIN", "MAX")]].dropna()
    return bool((bloco.nunique(axis=1) == 1).all())


tabela_red = pd.DataFrame(
    [{"analito": a, "família": f, "estatísticas idênticas": redundante(a)} for f, lista in FAMILIAS.items() for a in lista]
)
print(tabela_red.groupby("família")["estatísticas idênticas"].agg(["sum", "size"]).rename(columns={"sum": "idênticas", "size": "analitos"}))

# Remoção guiada pelos dados (sem usar o rótulo → sem risco de vazamento)
candidatas = [c for c in bruto.columns if c not in (ID, JAN, ALVO, "JANELA_IDX", "AGE_PERCENTIL")]
constantes = [c for c in candidatas if bruto[c].nunique(dropna=True) <= 1]
restantes = [c for c in candidatas if c not in constantes]
copias = bruto[restantes].T.duplicated()
ATRIBUTOS = [c for c, dup in zip(restantes, copias) if not dup]
print(f"\n{len(candidatas)} candidatas → {len(constantes)} constantes e {int(copias.sum())} cópias exatas removidas "
      f"→ {len(ATRIBUTOS)} atributos únicos")


def familia_de(coluna: str) -> str:
    """Família clínica de uma coluna (para agrupar importância e ausência)."""
    base = re.sub(r"_(MEAN|MEDIAN|MIN|MAX|DIFF|DIFF_REL)$", "", coluna)
    for f, lista in FAMILIAS.items():
        if base in lista:
            return f
    return "Demografia e comorbidades"
''')

md(r"""
### 5.2 Onde estão os buracos — e eles dizem algo?

**O que faz:** mede, para cada janela e família, a fração de linhas em que **a família inteira** está
ausente, separando quem foi para a UTI de quem não foi. Depois testa se a falta de sinais vitais nas
primeiras 2 h está associada ao desfecho (teste exato de Fisher).

**Por que:** imputar presume que o dado falta por acaso. Num hospital, a falta é decisão clínica: o
exame é pedido quando há suspeita, e o sinal vital é registrado com mais frequência quando o paciente
piora. Se a ausência prevê o desfecho, ela é **informativa (MNAR)**. Nesse caso convém dar ao modelo um
indicador "não medido" em vez de fingir que o valor imputado foi observado.

**Resultado esperado:** um terreno 3D de barras (janela × família × grupo). Exames faltam muito em
`4-6` e `6-12` e quase nunca em `> 12 h`. Sinais vitais faltam muito no início.

**O que os dados mostraram:** a ausência aqui é **pouco** informativa. Sem sinais vitais nas primeiras 2 h,
42,6 % foram para a UTI; com sinais vitais, 53,4 % (Fisher p = 0,07). Para os exames, 43,8 % contra
49,1 % (p = 0,34). A direção faz sentido clínico: quem chega estável é menos monitorado. O efeito,
porém, é pequeno nesta amostra. Os indicadores `NA · família` entram no modelo mesmo assim, porque
custam pouco e permitem verificar a hipótese sem presumi-la.
""")
code(r'''
grupo = bruto[ID].map(foi_uti)  # 1 = foi para a UTI em algum momento
linhas_aus = []
for f, lista in FAMILIAS.items():
    cols = [f"{a}_MEAN" for a in lista]
    toda_ausente = bruto[cols].isna().all(axis=1)
    for j, janela in enumerate(JANELAS):
        for g in (0, 1):
            sel = (bruto[JAN] == janela) & (grupo == g)
            linhas_aus.append({"família": f, "janela": janela, "grupo": g, "ausente": float(toda_ausente[sel].mean())})
ausencias = pd.DataFrame(linhas_aus)
display(ausencias.pivot_table(index="família", columns=["janela", "grupo"], values="ausente", observed=True)
        .rename(columns={0: "sem UTI", 1: "UTI"}).style.format("{:.0%}").background_gradient(cmap="Greys", vmin=0, vmax=1))

# Ausência informativa: sem sinais vitais na janela 0-2 x desfecho, só em quem não estava na UTI
w0 = bruto[(bruto[JAN] == "0-2") & (bruto[ALVO] == 0)].set_index(ID)
sem_vital = w0[[f"{a}_MEAN" for a in VITAIS]].isna().all(axis=1)
tab = pd.crosstab(sem_vital, foi_uti.loc[w0.index])
_, p_fisher = stats.fisher_exact(tab.values)
taxa = foi_uti.loc[w0.index].groupby(sem_vital).mean()
print(f"UTI entre quem tinha sinais vitais nas primeiras 2 h: {taxa.get(False, np.nan):.1%}  ·  "
      f"entre quem não tinha: {taxa.get(True, np.nan):.1%}  ·  Fisher p = {p_fisher:.2g}")
sem_exame = w0[[f"{a}_MEDIAN" for a in EXAMES]].isna().all(axis=1)
taxa_ex = foi_uti.loc[w0.index].groupby(sem_exame).mean()
_, p_ex = stats.fisher_exact(pd.crosstab(sem_exame, foi_uti.loc[w0.index]).values)
print(f"UTI entre quem tinha exames nas primeiras 2 h: {taxa_ex.get(False, np.nan):.1%}  ·  "
      f"entre quem não tinha: {taxa_ex.get(True, np.nan):.1%}  ·  Fisher p = {p_ex:.2g}")

dados_aus = {
    "familias": list(FAMILIAS), "janelas": [ROTULO_JANELA[j] for j in JANELAS],
    "valores": [[[float(ausencias.query("família == @f and janela == @j and grupo == @g")["ausente"].iloc[0])
                  for g in (0, 1)] for j in JANELAS] for f in FAMILIAS],
    "vital": {"com": float(taxa.get(False, np.nan)), "sem": float(taxa.get(True, np.nan)), "p": float(p_fisher)},
    "exame": {"com": float(taxa_ex.get(False, np.nan)), "sem": float(taxa_ex.get(True, np.nan)), "p": float(p_ex)},
}

corpo = r"""
<div class="grid gap-3 lg:grid-cols-12">
  <section class="card relative h-[480px] overflow-hidden lg:col-span-8" data-revelar>
    <div id="cena" class="absolute inset-0"></div>
    <div class="pointer-events-none absolute inset-x-0 top-0 flex items-start justify-between p-5">
      <div><p class="eyebrow flex items-center gap-2"><i data-lucide="box" class="size-3.5"></i> Terreno de ausências</p>
        <p class="mt-1 text-sm text-bone-200">altura = fração de linhas sem <em>nenhum</em> dado da família</p></div>
      <div class="pointer-events-auto" id="seg"></div>
    </div>
    <div class="pointer-events-none absolute bottom-4 left-5 flex gap-4 text-xs text-bone-300">
      <span class="flex items-center gap-1.5"><span class="size-2.5 rounded-full bg-alta"></span>nunca UTI</span>
      <span class="flex items-center gap-1.5"><span class="size-2.5 rounded-full bg-uti"></span>foi para a UTI</span>
      <span class="text-bone-500">arraste para girar · clique e role para zoom</span>
    </div>
  </section>
  <aside class="flex flex-col gap-3 lg:col-span-4">
    <div class="card p-5" data-revelar>
      <p class="eyebrow flex items-center gap-2"><i data-lucide="heart-pulse" class="size-3.5"></i> Sinais vitais nas primeiras 2 h</p>
      <div class="mt-4 space-y-3" id="vital"></div>
    </div>
    <div class="card p-5" data-revelar>
      <p class="eyebrow flex items-center gap-2"><i data-lucide="flask-conical" class="size-3.5"></i> Exames nas primeiras 2 h</p>
      <div class="mt-4 space-y-3" id="exame"></div>
    </div>
    <div class="card flex-1 p-5 text-xs leading-relaxed text-bone-400" data-revelar>
      <i data-lucide="info" class="mb-2 size-4 text-signal"></i>
      Se a chance de UTI muda conforme o dado existe ou não, a ausência é <b class="text-bone-100">informativa</b>.
      O modelo recebe um indicador "não medido" por família, em vez de tratar o valor imputado como observado.
    </div>
  </aside>
</div>
"""

script = r"""
const cena = cena3D($("#cena"), { posicao: [4.6, 3.4, 5.2], alvo: [0, 0.5, 0] });
const { scene } = cena;
const nF = D.familias.length, nJ = D.janelas.length;
const passoX = 0.78, passoZ = 0.62, largura = 0.2;
const geo = new THREE.BoxGeometry(largura, 1, largura); geo.translate(0, 0.5, 0);
const total = nF * nJ * 2;
const inst = new THREE.InstancedMesh(geo, new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.05 }), total);
const meta = [], alturas = new Float32Array(total), atual = new Float32Array(total).fill(0.001);
const cores = [new THREE.Color(COR.alta), new THREE.Color(COR.uti)];
const dummy = new THREE.Object3D();
let k = 0;
D.familias.forEach((f, fi) => D.janelas.forEach((j, ji) => [0, 1].forEach((g) => {
  meta.push({ f, j, g, v: D.valores[fi][ji][g] });
  alturas[k] = Math.max(0.002, D.valores[fi][ji][g] * 2.2);
  inst.setColorAt(k, cores[g]);
  k++;
})));
scene.add(inst);
const posicionar = () => {
  meta.forEach((mm, i) => {
    const fi = Math.floor(i / (nJ * 2)), ji = Math.floor(i / 2) % nJ;
    dummy.position.set((ji - (nJ - 1) / 2) * passoX + (mm.g ? 0.12 : -0.12), 0, (fi - (nF - 1) / 2) * passoZ);
    dummy.scale.set(1, atual[i], 1); dummy.updateMatrix(); inst.setMatrixAt(i, dummy.matrix);
  });
  inst.instanceMatrix.needsUpdate = true;
};
posicionar();
// Crescimento das barras (GSAP) — e de novo quando muda o grupo exibido
function crescer(filtro) {
  const alvo = Array.from(alturas, (h, i) => (filtro === "ambos" || String(meta[i].g) === filtro ? h : 0.002));
  const o = { t: 0 }, de = atual.slice();
  gsap.to(o, { t: 1, duration: REDUZIR ? 0 : 1.1, ease: "expo.out", onUpdate: () => {
    for (let i = 0; i < total; i++) atual[i] = de[i] + (alvo[i] - de[i]) * o.t;
    posicionar();
  } });
}
segmentado($("#seg"), [["ambos", "Ambos"], ["0", "Nunca UTI"], ["1", "UTI"]], "ambos", crescer);

// Piso, grade e rótulos dos eixos
const piso = new THREE.Mesh(new THREE.PlaneGeometry(nJ * passoX + 0.6, nF * passoZ + 0.6),
  new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.025 }));
piso.rotation.x = -Math.PI / 2; scene.add(piso);
D.janelas.forEach((j, ji) => { const s = rotulo3D(j, { tamanho: 0.13 }); s.position.set((ji - (nJ - 1) / 2) * passoX, 0.02, (nF / 2) * passoZ + 0.35); scene.add(s); });
D.familias.forEach((f, fi) => { const s = rotulo3D(f, { tamanho: 0.12 }); s.center.set(1, 0.5);
  s.position.set(-(nJ / 2) * passoX - 0.15, 0.02, (fi - (nF - 1) / 2) * passoZ); scene.add(s); });
[0.25, 0.5, 0.75, 1].forEach((v) => { const s = rotulo3D(pct(v, 0), { tamanho: 0.1, cor: "#6f6c65" }); s.position.set((nJ / 2) * passoX + 0.25, v * 2.2, -(nF / 2) * passoZ); scene.add(s); });

// Hover: destaca a barra e mostra a tooltip
let antes = -1;
passarMouse(cena, [inst], (obj, i, e) => {
  if (antes >= 0) inst.setColorAt(antes, cores[meta[antes].g]);
  if (i == null) { dica(null); antes = -1; inst.instanceColor.needsUpdate = true; return; }
  const mm = meta[i];
  inst.setColorAt(i, new THREE.Color("#f3f1ea")); inst.instanceColor.needsUpdate = true; antes = i;
  dica(`<b>${mm.f}</b> · ${mm.j}<br>${bolinha(cores[mm.g].getStyle())}${mm.g ? "foi para a UTI" : "nunca UTI"}: <b>${pct(mm.v)}</b> sem nenhum dado`, e.clientX, e.clientY);
});

// Cartões de ausência informativa (barras animadas com Motion)
function cartao(id, d) {
  const linha = (rot, v, cor) => `<div><div class="mb-1 flex justify-between text-xs"><span class="text-bone-300">${rot}</span>
    <span class="font-mono tabular-nums text-bone-100">${pct(v)} UTI</span></div>
    <div class="h-2 overflow-hidden rounded-full bg-white/[0.06]"><div class="barra h-full rounded-full" style="width:0;background:${cor}" data-v="${v}"></div></div></div>`;
  $(id).innerHTML = linha("com registro", d.com, COR.alta) + linha("sem nenhum registro", d.sem, COR.uti) +
    `<p class="font-mono text-[11px] text-bone-500">Fisher p = ${d.p < 0.001 ? d.p.toExponential(1) : fmt(d.p, 3)}</p>`;
}
cartao("#vital", D.vital); cartao("#exame", D.exame);
$$(".barra").forEach((b, i) => Motion.animate(b, { width: (+b.dataset.v * 100).toFixed(1) + "%" }, { delay: 0.4 + i * 0.1, type: "spring", stiffness: 80, damping: 18 }));
icones(); revelar();
"""
widget("02_terreno_ausencias", corpo, script, dados_aus, altura=540, three=True, titulo="Terreno de ausências")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 6. Definição da tarefa — e o que o modelo pode ver

**O que faz:** define a pergunta de forma que um hospital poderia usá-la. Na janela `k`:

- entram só os pacientes **que ainda não estão na UTI** em `k`. Prever a UTI de quem já está lá é
  trivial e inútil, e os autores do dataset alertam sobre isso;
- o alvo é **ir para a UTI em alguma janela posterior**;
- os atributos usam **só o que já foi medido até `k`**: o último valor conhecido é carregado para frente
  (*forward fill*), e cada família ganha um indicador `NA · família` = 1 se nunca foi medida até ali;
- a validação cruzada é **por paciente**. Como cada paciente vira uma única linha na janela, nenhuma
  pessoa aparece no treino e no teste ao mesmo tempo.

Também define os três modelos usados no resto do notebook:

| Modelo | Por que está aqui |
|---|---|
| Regressão logística (L2, C = 0,1) | linha de base linear e interpretável |
| Random forest (500 árvores) | não linear, robusta a escala, boa com poucos dados |
| Gradient boosting (histograma, profundidade 3) | estado da arte em tabelas; aceita `NaN` nativamente |

A imputação da mediana fica **dentro** do *pipeline*. Assim a mediana é aprendida só no treino de cada
dobra, sem espiar o teste.

**Resultado esperado:** a coorte da janela `0–2 h` tem **353 pacientes** (32 já estavam na UTI e saem),
dos quais **46,2 %** vão para a UTI depois. São 92 atributos: 84 únicos + 8 indicadores de ausência.
""")
code(r'''
def montar_atributos(janela: str, modo: str = "passado") -> tuple[pd.DataFrame, pd.Series]:
    """Atributos e alvo de quem ainda não está na UTI na `janela`.

    modo="passado": só informação disponível até a janela (último valor conhecido + indicadores de ausência).
    modo="kaggle":  a receita sugerida no Kaggle — preenche para frente E para trás dentro do paciente.
                    O preenchimento para trás traz valores do futuro (é o vazamento estudado na §7).
    """
    k = JANELAS.index(janela)
    em_risco = bruto.loc[(bruto["JANELA_IDX"] == k) & (bruto[ALVO] == 0), ID].to_numpy()
    if modo == "passado":
        hist = bruto[bruto["JANELA_IDX"] <= k]
        cheio = hist.groupby(ID)[ATRIBUTOS].ffill()
        cheio[[ID, "JANELA_IDX"]] = hist[[ID, "JANELA_IDX"]]
    elif modo == "kaggle":
        cheio = bruto.groupby(ID)[ATRIBUTOS].ffill().groupby(bruto[ID]).bfill()
        cheio[[ID, "JANELA_IDX"]] = bruto[[ID, "JANELA_IDX"]]
    else:
        raise ValueError(modo)
    X = cheio[cheio["JANELA_IDX"] == k].set_index(ID).loc[em_risco, ATRIBUTOS].copy()
    for f in FAMILIAS:
        cols = [c for c in ATRIBUTOS if familia_de(c) == f]
        X[f"NA · {f}"] = X[cols].isna().all(axis=1).astype(float)
    y = bruto[bruto["JANELA_IDX"] > k].groupby(ID)[ALVO].max().loc[em_risco]
    return X, y.astype(int)


MODELOS = {
    "Regressão logística": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                         LogisticRegression(C=0.1, max_iter=5000)),
    "Random forest": make_pipeline(SimpleImputer(strategy="median"),
                                   RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features="sqrt",
                                                          random_state=SEED, n_jobs=-1)),
    "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250,
                                                        l2_regularization=1.0, random_state=SEED),
}
CORES_MODELO = {"Regressão logística": COR["alta"], "Random forest": COR["verde"], "Gradient boosting": COR["uti"]}


def validar(modelo, X: pd.DataFrame, y: pd.Series, repeticoes: int = 5, dobras: int = 5, seed: int = SEED):
    """Validação cruzada estratificada repetida (uma linha = um paciente).

    Devolve as AUROCs de cada repetição e a probabilidade fora-da-dobra média por paciente.
    """
    probs = np.zeros((repeticoes, len(y)))
    for r in range(repeticoes):
        for tr, te in StratifiedKFold(dobras, shuffle=True, random_state=seed + r).split(X, y):
            ajustado = clone(modelo).fit(X.iloc[tr], y.iloc[tr])
            probs[r, te] = ajustado.predict_proba(X.iloc[te])[:, 1]
    return np.array([roc_auc_score(y, p) for p in probs]), probs.mean(axis=0)


X0, y0 = montar_atributos("0-2", "passado")
print(f"Janela 0–2 h: {len(y0)} pacientes fora da UTI ({(bruto.loc[bruto['JANELA_IDX'] == 0, ALVO] == 1).sum()} já entraram na UTI "
      f"e foram excluídos) · {y0.mean():.1%} vão para a UTI depois · {X0.shape[1]} atributos")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 7. Vazamento temporal: a receita que copia o futuro

**O que faz:** compara duas formas de preencher os buracos da janela `0–2 h`:

- **receita do Kaggle** — `ffill` + `bfill` dentro do paciente. O `bfill` copia para a admissão o
  primeiro valor medido **depois**, inclusive valores coletados já dentro da UTI;
- **só o passado** — `ffill` e indicadores de ausência. É o que um sistema em produção teria às 2 h.

Para cada modelo, roda a validação cruzada 5 × 5 nos dois cenários e conta **quantas células da janela
0–2 h vieram do futuro**, e quantas delas vieram de uma janela em que o paciente já estava na UTI.

**Por que:** é o erro mais comum nos notebooks públicos deste dataset. A AUROC sobe porque o modelo vê
exames da piora, coisa que nunca estaria disponível na hora da decisão. O número fica bonito no
notebook e falha à beira do leito.

**Resultado esperado:**
- **53 %** das células da janela 0–2 h são preenchidas com valores do futuro (15 786 de 29 652);
- **12 %** dessas vêm de janelas em que o paciente **já estava na UTI**;
- a AUROC infla **+0,037** no gradient boosting (0,742 → 0,779), **+0,057** na logística e **+0,061** na
  random forest (0,745 → 0,806). É uma diferença do tamanho da que separa um modelo "medíocre" de um "bom".
""")
code(r'''
# 1) De onde vem cada célula preenchida pelo bfill na janela 0-2?
pacs = bruto[ID].unique()
cubo = bruto[ATRIBUTOS].to_numpy(dtype=float).reshape(len(pacs), len(JANELAS), len(ATRIBUTOS))
uti_cubo = bruto[ALVO].to_numpy().reshape(len(pacs), len(JANELAS))
em_risco0 = uti_cubo[:, 0] == 0
vazio0 = np.isnan(cubo[em_risco0, 0, :])
origem_futuro = np.full(vazio0.shape, -1)
for j in range(len(JANELAS) - 1, 0, -1):            # a janela mais próxima com valor vence
    tem = ~np.isnan(cubo[em_risco0, j, :])
    origem_futuro[vazio0 & tem] = j
celulas_total = vazio0.size
de_janela = {ROTULO_JANELA[JANELAS[j]]: int((origem_futuro == j).sum()) for j in range(1, len(JANELAS))}
da_uti = int(sum(((origem_futuro == j) & (uti_cubo[em_risco0, j][:, None] == 1)).sum() for j in range(1, len(JANELAS))))
vindas_futuro = int((origem_futuro > 0).sum())
print(f"Células da janela 0–2 h (pacientes em risco): {celulas_total:,}")
print(f"  vazias no dado bruto: {vazio0.sum():,} ({vazio0.mean():.1%})")
print(f"  preenchidas pelo bfill com valores do futuro: {vindas_futuro:,} ({vindas_futuro / celulas_total:.1%} de todas)")
print(f"  … medidas quando o paciente JÁ ESTAVA na UTI: {da_uti:,} ({da_uti / max(vindas_futuro, 1):.1%} das vindas do futuro)")
print("  por janela de origem:", de_janela)

# 2) Quanto isso infla o desempenho?
Xk, yk = montar_atributos("0-2", "kaggle")
vaz = []
for nome, modelo in MODELOS.items():
    for modo, (X_, y_) in {"Receita do Kaggle": (Xk, yk), "Só o passado": (X0, y0)}.items():
        aucs, _ = validar(modelo, X_, y_)
        vaz.append({"modelo": nome, "cenário": modo, "AUROC": aucs.mean(), "dp": aucs.std(ddof=1)})
vaz = pd.DataFrame(vaz)
tabela_vaz = vaz.pivot(index="modelo", columns="cenário", values="AUROC")
tabela_vaz["inflação"] = tabela_vaz["Receita do Kaggle"] - tabela_vaz["Só o passado"]
display(tabela_vaz)

dados_vaz = {
    "janelas": [ROTULO_JANELA[j] for j in JANELAS], "de_janela": list(de_janela.values()),
    "total": celulas_total, "vazias": int(vazio0.sum()), "futuro": vindas_futuro, "da_uti": da_uti,
    "modelos": list(MODELOS), "cores": [CORES_MODELO[m] for m in MODELOS],
    "auc": {m: {c: [float(r.AUROC), float(r.dp)] for c, r in vaz[vaz.modelo == m].set_index("cenário").iterrows()} for m in MODELOS},
}

corpo = r"""
<div class="grid gap-3 lg:grid-cols-12">
  <section class="card p-6 lg:col-span-7" data-revelar>
    <div class="flex flex-wrap items-center justify-between gap-3">
      <p class="eyebrow flex items-center gap-2"><i data-lucide="shield-alert" class="size-3.5"></i> De onde vêm os valores da admissão</p>
      <div id="seg"></div>
    </div>
    <svg id="fluxo" class="mt-5 w-full overflow-visible" viewBox="0 0 560 230" role="img" aria-label="Fluxo de valores das janelas futuras para a janela de admissão"></svg>
    <div class="mt-4 grid grid-cols-3 gap-2 text-center">
      <div class="rounded-2xl border border-line p-3"><p class="font-mono text-xl tabular-nums text-bone-50" id="n-vazias">0</p><p class="text-[11px] text-bone-400">células vazias em 0–2 h</p></div>
      <div class="rounded-2xl border border-line p-3"><p class="font-mono text-xl tabular-nums text-bone-50" id="n-futuro">0</p><p class="text-[11px] text-bone-400">preenchidas com o futuro</p></div>
      <div class="rounded-2xl border border-uti/40 bg-uti/[0.06] p-3"><p class="font-mono text-xl tabular-nums text-uti" id="n-uti">0</p><p class="text-[11px] text-bone-400">medidas já dentro da UTI</p></div>
    </div>
  </section>
  <section class="card p-6 lg:col-span-5" data-revelar>
    <p class="eyebrow flex items-center gap-2"><i data-lucide="chart-no-axes-column" class="size-3.5"></i> AUROC · validação 5 × 5</p>
    <div id="barras" class="mt-5 space-y-5"></div>
    <p id="nota" class="mt-5 text-xs leading-relaxed text-bone-400"></p>
  </section>
</div>
"""

script = r"""
const svg = $("#fluxo"), xs = D.janelas.map((_, i) => 50 + i * 115), yN = 150;
const maxF = Math.max(...D.de_janela, 1);
const arcos = [];
D.janelas.forEach((j, i) => {
  if (i > 0) {
    const n = D.de_janela[i - 1], larg = 2 + (n / maxF) * 22, alt = 30 + i * 22;
    const p = svgEl("path", { d: `M${xs[i]},${yN - 22} C${xs[i]},${yN - 22 - alt * 1.6} ${xs[0]},${yN - 22 - alt * 1.6} ${xs[0]},${yN - 22}`,
      fill: "none", stroke: i >= 3 ? COR.uti : COR.coral, "stroke-width": larg, "stroke-linecap": "round", opacity: 0.55 }, svg);
    p.addEventListener("pointermove", (e) => dica(`<b>${fmt(n)}</b> células copiadas de <b>${j}</b> para 0–2 h`, e.clientX, e.clientY));
    p.addEventListener("pointerleave", () => dica(null));
    arcos.push(p);
  }
  const g = svgEl("g", {}, svg);
  svgEl("rect", { x: xs[i] - 42, y: yN - 20, width: 84, height: 40, rx: 14, fill: i ? "rgba(255,255,255,.04)" : "rgba(142,240,200,.12)",
                  stroke: i ? "rgba(255,255,255,.1)" : "#8ef0c8" }, g);
  svgEl("text", { x: xs[i], y: yN + 5, "text-anchor": "middle", class: "fill-bone-100 text-[12px] font-semibold" }, g).textContent = j;
  svgEl("text", { x: xs[i], y: yN + 42, "text-anchor": "middle", class: "fill-bone-500 font-mono text-[9px]" }, g).textContent =
    i ? "futuro" : "decisão aqui";
});
svgEl("line", { x1: 8, x2: 552, y1: yN + 60, y2: yN + 60, stroke: "rgba(255,255,255,.1)" }, svg);
svgEl("text", { x: 552, y: yN + 75, "text-anchor": "end", class: "fill-bone-500 text-[10px]" }, svg).textContent = "tempo desde a admissão →";
arcos.forEach((a, i) => desenhar(a, 1.2, 0.2 + i * 0.15));
// Partículas: GSAP percorre cada arco de trás para frente (o valor "voltando no tempo")
const particulas = arcos.map((a) => {
  const c = svgEl("circle", { r: 3, fill: "#f3f1ea" }, svg); const L = a.getTotalLength(); const o = { t: 0 };
  const tw = gsap.to(o, { t: 1, duration: 2.4, repeat: -1, ease: "none", delay: Math.random(), onUpdate: () => {
    const pt = a.getPointAtLength(o.t * L); c.setAttribute("cx", pt.x); c.setAttribute("cy", pt.y); } });
  return { c, tw };
});
contar($("#n-vazias"), D.vazias); contar($("#n-futuro"), D.futuro); contar($("#n-uti"), D.da_uti);

// Barras de AUROC dos dois cenários
const cen = ["Receita do Kaggle", "Só o passado"];
const x = escala(0.5, 0.9, 0, 100);
$("#barras").innerHTML = D.modelos.map((m, i) => `
  <div><p class="mb-2 flex items-center text-sm text-bone-100">${bolinha(D.cores[i])}${m}</p>
  ${cen.map((c) => `<div class="mb-1.5 grid grid-cols-[6.5rem_1fr_3.5rem] items-center gap-2 text-xs" data-cen="${c}">
     <span class="text-bone-400">${c === cen[0] ? "Kaggle (bfill)" : "só passado"}</span>
     <div class="relative h-3 rounded-full bg-white/[0.05]"><div class="barra absolute inset-y-0 left-0 rounded-full" style="width:0;background:${D.cores[i]};opacity:${c === cen[0] ? 0.45 : 1}"
       data-w="${x(D.auc[m][c][0])}"></div>
       <div class="absolute top-1/2 h-px -translate-y-1/2 bg-bone-100" style="left:${x(D.auc[m][c][0] - D.auc[m][c][1])}%;width:${x(D.auc[m][c][0] + D.auc[m][c][1]) - x(D.auc[m][c][0] - D.auc[m][c][1])}%"></div></div>
     <span class="text-right font-mono tabular-nums text-bone-100">${fmt(D.auc[m][c][0], 3)}</span></div>`).join("")}
  </div>`).join("") + `<p class="font-mono text-[10px] text-bone-500">eixo de 0,50 a 0,90 · traço = ±1 desvio-padrão entre repetições</p>`;
$$(".barra").forEach((b, i) => Motion.animate(b, { width: b.dataset.w + "%" }, { delay: 0.3 + i * 0.08, type: "spring", stiffness: 70, damping: 16 }));
const infl = D.modelos.map((m) => D.auc[m][cen[0]][0] - D.auc[m][cen[1]][0]);
$("#nota").innerHTML = `A receita do Kaggle infla a AUROC em <b class="text-bone-100">+${fmt(Math.min(...infl), 3)} a +${fmt(Math.max(...infl), 3)}</b>.
  Daqui em diante, o notebook usa só o passado.`;

segmentado($("#seg"), [["kaggle", "Receita do Kaggle"], ["passado", "Só o passado"]], "kaggle", (v) => {
  const ver = v === "kaggle";
  arcos.forEach((a) => gsap.to(a, { opacity: ver ? 0.55 : 0.04, duration: 0.5 }));
  particulas.forEach(({ c, tw }) => { c.style.opacity = ver ? 1 : 0; ver ? tw.resume() : tw.pause(); });
  $$("[data-cen]").forEach((l) => gsap.to(l, { opacity: (l.dataset.cen === cen[0]) === ver ? 1 : 0.35, duration: 0.4 }));
});
icones(); revelar();
"""
widget("03_vazamento_temporal", corpo, script, dados_vaz, altura=560, titulo="Vazamento temporal")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 8. Dinâmica dos sinais vitais antes da UTI

**O que faz:** para cada sinal vital e cada janela, calcula a **mediana e o intervalo interquartil**
dos valores **observados** (sem imputação), separando quem foi para a UTI de quem não foi. As linhas
medidas **depois** da entrada na UTI ficam de fora.

**Por que:** dentro da UTI o paciente recebe oxigênio, sedação e vasopressor, e os sinais passam a
refletir o tratamento, não a doença. A pergunta útil é *como estavam os sinais antes*. A escala é a
normalizada pelos autores, entre −1 e 1. Compare as curvas entre si, não com valores de referência
clínicos.

**Resultado esperado:** seis painéis pequenos. Já em `0–2 h`, quem vai para a UTI tem **pressão diastólica
mais baixa** (Mann-Whitney p = 0,003), **frequência respiratória mais alta** (p = 0,035) e saturação de O₂
um pouco menor (p = 0,09). Atenção: só ~50 pacientes por grupo têm sinais vitais nessa janela.
""")
code(r'''
NOMES_VITAIS = {"BLOODPRESSURE_DIASTOLIC": "Pressão diastólica", "BLOODPRESSURE_SISTOLIC": "Pressão sistólica",
                "HEART_RATE": "Frequência cardíaca", "RESPIRATORY_RATE": "Frequência respiratória",
                "TEMPERATURE": "Temperatura", "OXYGEN_SATURATION": "Saturação de O₂"}
antes_uti = bruto[bruto[ALVO] == 0]                     # só medidas anteriores à UTI
g_antes = antes_uti[ID].map(foi_uti)
dinamica = {"janelas": [ROTULO_JANELA[j] for j in JANELAS], "sinais": []}
linhas_tab = []
for a, nome in NOMES_VITAIS.items():
    serie = {"nome": nome, "grupos": []}
    for g in (0, 1):
        pontos = []
        for j in JANELAS:
            v = antes_uti.loc[(antes_uti[JAN] == j) & (g_antes == g), f"{a}_MEAN"].dropna()
            pontos.append([float(v.quantile(0.25)), float(v.median()), float(v.quantile(0.75)), int(len(v))] if len(v) >= 5 else None)
        serie["grupos"].append(pontos)
    # Diferença na primeira janela com dado suficiente: Mann-Whitney entre os grupos
    v0 = antes_uti.loc[antes_uti[JAN] == "0-2", [f"{a}_MEAN"]].assign(g=g_antes).dropna()
    u = stats.mannwhitneyu(v0.loc[v0.g == 1, f"{a}_MEAN"], v0.loc[v0.g == 0, f"{a}_MEAN"])
    serie["p0"] = float(u.pvalue)
    linhas_tab.append({"sinal": nome, "mediana UTI (0–2 h)": v0.loc[v0.g == 1, f"{a}_MEAN"].median(),
                       "mediana sem UTI (0–2 h)": v0.loc[v0.g == 0, f"{a}_MEAN"].median(), "Mann-Whitney p": u.pvalue,
                       "n (UTI / sem)": f"{(v0.g == 1).sum()} / {(v0.g == 0).sum()}"})
    dinamica["sinais"].append(serie)
display(pd.DataFrame(linhas_tab).set_index("sinal"))

corpo = r"""
<section class="card p-6" data-revelar>
  <div class="flex flex-wrap items-end justify-between gap-3">
    <div><p class="eyebrow flex items-center gap-2"><i data-lucide="activity" class="size-3.5"></i> Sinais vitais antes da UTI</p>
      <p class="mt-1 text-sm text-bone-300">mediana (linha) e intervalo interquartil (faixa) · escala normalizada −1 a 1</p></div>
    <div class="flex items-center gap-4 text-xs text-bone-300">
      <span class="flex items-center gap-1.5"><span class="h-0.5 w-4 rounded bg-alta"></span>nunca UTI</span>
      <span class="flex items-center gap-1.5"><span class="h-0.5 w-4 rounded bg-uti"></span>vai para a UTI</span>
      <div id="seg"></div>
    </div>
  </div>
  <div id="grade" class="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-3"></div>
</section>
"""

script = r"""
const cores = [COR.alta, COR.uti];
const W = 300, H = 150, m = { l: 30, r: 10, t: 12, b: 24 };
const x = (i) => m.l + i * ((W - m.l - m.r) / (D.janelas.length - 1));
const graficos = D.sinais.map((s) => {
  const card = document.createElement("div");
  card.className = "rounded-2xl border border-line bg-white/[0.015] p-4 transition-colors hover:border-white/20";
  card.innerHTML = `<div class="flex items-baseline justify-between"><p class="text-sm font-medium text-bone-100">${s.nome}</p>
    <p class="font-mono text-[10px] text-bone-500">0–2 h: p ${s.p0 < 0.001 ? "< 0,001" : "= " + fmt(s.p0, 3)}</p></div>`;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "mt-2 w-full overflow-visible" }, card);
  $("#grade").append(card);
  const vals = s.grupos.flat().filter(Boolean).flatMap((p) => [p[0], p[2]]);
  const y = escala(Math.min(...vals) - 0.05, Math.max(...vals) + 0.05, H - m.b, m.t);
  [0, 0.5, 1].forEach((t) => { const v = Math.min(...vals) + t * (Math.max(...vals) - Math.min(...vals));
    svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: "rgba(255,255,255,.05)" }, svg);
    svgEl("text", { x: m.l - 6, y: y(v) + 3, "text-anchor": "end", class: "fill-bone-500 font-mono text-[8px]" }, svg).textContent = fmt(v, 2); });
  D.janelas.forEach((j, i) => svgEl("text", { x: x(i), y: H - 6, "text-anchor": "middle", class: "fill-bone-500 text-[9px]" }, svg).textContent = j);
  const camadas = s.grupos.map((pts, g) => {
    const ok = pts.map((p, i) => [p, i]).filter(([p]) => p);
    const faixa = svgEl("path", { d: ok.map(([p, i], k) => `${k ? "L" : "M"}${x(i)},${y(p[2])}`).join("") +
      ok.slice().reverse().map(([p, i]) => `L${x(i)},${y(p[0])}`).join("") + "Z", fill: cores[g], opacity: 0.12 }, svg);
    const linha = svgEl("path", { d: ok.map(([p, i], k) => `${k ? "L" : "M"}${x(i)},${y(p[1])}`).join(""), fill: "none",
      stroke: cores[g], "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round" }, svg);
    const pontos = ok.map(([p, i]) => svgEl("circle", { cx: x(i), cy: y(p[1]), r: 3.5, fill: "#07090b", stroke: cores[g], "stroke-width": 2 }, svg));
    return { faixa, linha, pontos };
  });
  // hover por janela: crosshair + tooltip com mediana, IQR e n de cada grupo
  const cruz = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "rgba(255,255,255,.25)", "stroke-dasharray": "3 3", opacity: 0 }, svg);
  D.janelas.forEach((j, i) => {
    const alvo = svgEl("rect", { x: x(i) - 26, y: 0, width: 52, height: H, fill: "transparent" }, svg);
    alvo.addEventListener("pointermove", (e) => {
      cruz.setAttribute("x1", x(i)); cruz.setAttribute("x2", x(i)); cruz.setAttribute("opacity", 1);
      dica(`<b>${s.nome}</b> · ${j}<br>` + s.grupos.map((pts, g) => pts[i]
        ? `${bolinha(cores[g])}${g ? "UTI" : "sem UTI"}: <b>${fmt(pts[i][1], 2)}</b> <span style="opacity:.6">[${fmt(pts[i][0], 2)}; ${fmt(pts[i][2], 2)}] n=${pts[i][3]}</span>`
        : `${bolinha(cores[g])}${g ? "UTI" : "sem UTI"}: poucos dados`).join("<br>"), e.clientX, e.clientY);
    });
    alvo.addEventListener("pointerleave", () => { cruz.setAttribute("opacity", 0); dica(null); });
  });
  return camadas;
});
// Desenho em sequência (ScrollTrigger dispara quando o painel entra na tela)
ScrollTrigger.create({ trigger: "#grade", start: "top 85%", once: true, onEnter: () =>
  graficos.forEach((c, k) => c.forEach((cam, g) => { desenhar(cam.linha, 1, k * 0.08 + g * 0.15);
    gsap.from(cam.faixa, { opacity: 0, duration: 0.8, delay: k * 0.08 + 0.3 });
    gsap.from(cam.pontos, { attr: { r: 0 }, duration: 0.4, stagger: 0.05, delay: k * 0.08 + 0.5, ease: "back.out(3)" }); })) });
segmentado($("#seg"), [["ambos", "Ambos"], ["0", "Sem UTI"], ["1", "UTI"]], "ambos", (v) =>
  graficos.forEach((c) => c.forEach((cam, g) => gsap.to([cam.faixa, cam.linha, ...cam.pontos], { opacity: v === "ambos" || v === String(g) ? 1 : 0.08, duration: 0.35 }))));
icones(); revelar();
"""
widget("04_dinamica_vitais", corpo, script, dinamica, altura=520, titulo="Dinâmica dos sinais vitais")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 9. Trajetórias 3D dos pacientes

**O que faz:**

1. Monta um "estado clínico" por paciente e janela com os 6 sinais vitais e 10 exames-chave (PCR,
   lactato, linfócitos, neutrófilos, D-dímero, ureia, creatinina, saturação venosa, pH arterial e
   leucócitos), usando só o último valor conhecido até aquela janela.
2. Padroniza e projeta em **3 componentes principais (PCA)**.
3. Desenha cada paciente como uma **trajetória** de 5 pontos.

As curvas grossas são o trajeto mediano de cada grupo. Um controle desliza o tempo: os pontos andam de
janela em janela, animados com GSAP.

**Por que:** o modelo recebe uma linha por paciente, mas a doença é um movimento. Ver as trajetórias
mostra se os grupos se separam desde a admissão ou só depois, e quanto se sobrepõem. Essa sobreposição
é a fonte da incerteza que aparece na §12.

**Ressalva honesta:** a PCA mostra direções de maior *variância*, não de maior *separação*. Se os
grupos se misturam aqui, um modelo não linear ainda pode separá-los melhor (§10). Pontos com anel
marcam janelas em que o paciente já estava na UTI.

**Resultado esperado:** os 3 componentes explicam **38,6 %** da variância. O CP1 (18,6 %) é um eixo
inflamatório-renal, com carga em neutrófilos, leucócitos, ureia, creatinina e PCR. Na animação, o grupo
UTI deriva ao longo do CP1 com o passar das janelas, mas a sobreposição em `0–2 h` é grande.
""")
code(r'''
ESTADO = [f"{a}_MEAN" for a in VITAIS] + [f"{a}_MEDIAN" for a in
          ["PCR", "LACTATE", "LINFOCITOS", "NEUTROPHILES", "DIMER", "UREA", "CREATININ", "SAT02_VENOUS", "PH_ARTERIAL", "LEUKOCYTES"]]
estado = bruto.groupby(ID)[ESTADO].ffill()                          # só passado
estado = estado.fillna(estado.median())
Z = StandardScaler().fit_transform(estado)
pca = PCA(n_components=3, random_state=SEED).fit(Z)
P = pca.transform(Z)
# Escala robusta: o percentil 98 de |CP| vira 1,3 e os poucos extremos são cortados em ±2. Dividir
# pelo máximo deixaria a nuvem minúscula por causa de 2 ou 3 pacientes com exames muito fora da curva.
P = np.clip(P / np.percentile(np.abs(P), 98, axis=0) * 1.3, -2, 2)
var = pca.explained_variance_ratio_
cargas = pd.DataFrame(pca.components_.T, index=[c.rsplit("_", 1)[0] for c in ESTADO], columns=["CP1", "CP2", "CP3"])
print(f"Variância explicada: CP1 {var[0]:.1%} · CP2 {var[1]:.1%} · CP3 {var[2]:.1%} (total {var.sum():.1%})")
display(cargas.round(2).sort_values("CP1", key=np.abs, ascending=False).head(8))

traj = P.reshape(len(pacs), len(JANELAS), 3)
desfecho = foi_uti.loc[pacs].to_numpy()
medianas = [np.median(traj[desfecho == g], axis=0) for g in (0, 1)]
dados_traj = {
    "janelas": [ROTULO_JANELA[j] for j in JANELAS],
    "traj": np.round(traj, 3), "grupo": desfecho, "na_uti": uti_cubo, "ids": pacs,
    "medianas": [np.round(m_, 3) for m_ in medianas],
    "var": var, "eixos": [", ".join(cargas[c].abs().sort_values(ascending=False).index[:2]) for c in cargas],
}

corpo = r"""
<section class="card relative h-[560px] overflow-hidden" data-revelar>
  <div id="cena" class="absolute inset-0"></div>
  <div class="pointer-events-none absolute inset-x-0 top-0 flex flex-wrap items-start justify-between gap-3 p-5">
    <div><p class="eyebrow flex items-center gap-2"><i data-lucide="orbit" class="size-3.5"></i> Trajetórias em 3 componentes principais</p>
      <p class="mt-1 font-mono text-[11px] text-bone-400" id="var"></p></div>
    <div class="pointer-events-auto flex flex-wrap items-center gap-2">
      <div id="seg"></div>
      <button id="girar" type="button" class="rounded-full border border-line bg-ink-950/70 px-3 py-1.5 text-xs text-bone-200 backdrop-blur hover:border-white/20">
        <i data-lucide="rotate-3d" class="mr-1 inline size-3.5"></i>girar</button>
    </div>
  </div>
  <div class="absolute inset-x-0 bottom-0 flex flex-wrap items-center gap-4 p-5">
    <button id="tocar" type="button" class="grid size-10 place-items-center rounded-full bg-bone-50 text-ink-950" aria-label="Animar no tempo"><i data-lucide="play" class="size-4"></i></button>
    <div class="min-w-56 flex-1">
      <input id="tempo" type="range" min="0" max="4" step="0.01" value="0" class="w-full" aria-label="Janela de tempo">
      <div class="mt-1 flex justify-between font-mono text-[10px] text-bone-500" id="marcas"></div>
    </div>
    <div class="flex gap-3 text-xs text-bone-300">
      <span class="flex items-center gap-1.5"><span class="size-2.5 rounded-full bg-alta"></span>nunca UTI</span>
      <span class="flex items-center gap-1.5"><span class="size-2.5 rounded-full bg-uti"></span>vai para a UTI</span>
      <span class="flex items-center gap-1.5"><span class="size-2.5 rounded-full border-2 border-bone-100"></span>já na UTI</span>
    </div>
  </div>
</section>
"""

script = r"""
const cena = cena3D($("#cena"), { posicao: [3.6, 2.3, 4.2] });
const { scene, controls, aCadaQuadro } = cena;
const N = D.traj.length, nJ = D.janelas.length;
$("#var").textContent = D.var.map((v, i) => `CP${i + 1} ${pct(v)} (${D.eixos[i]})`).join(" · ");
$("#marcas").innerHTML = D.janelas.map((j) => `<span>${j}</span>`).join("");
const cores = [new THREE.Color(COR.alta), new THREE.Color(COR.uti)];

// Trajetórias finas (uma LineSegments para todas → 1 draw call)
const seg = [], segCor = [];
D.traj.forEach((t, i) => { for (let j = 0; j < nJ - 1; j++) { seg.push(...t[j], ...t[j + 1]); const c = cores[D.grupo[i]]; segCor.push(c.r, c.g, c.b, c.r, c.g, c.b); } });
const gLinhas = new THREE.BufferGeometry();
gLinhas.setAttribute("position", new THREE.Float32BufferAttribute(seg, 3));
gLinhas.setAttribute("color", new THREE.Float32BufferAttribute(segCor, 3));
const linhas = new THREE.LineSegments(gLinhas, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.12, depthWrite: false }));
scene.add(linhas);

// Pontos: textura circular desenhada em canvas; anel para "já na UTI"
function textura(anel) {
  const c = document.createElement("canvas"); c.width = c.height = 64; const x = c.getContext("2d");
  x.beginPath(); x.arc(32, 32, 26, 0, Math.PI * 2); x.fillStyle = "#fff"; x.fill();
  if (anel) { x.lineWidth = 7; x.strokeStyle = "#000"; x.beginPath(); x.arc(32, 32, 17, 0, Math.PI * 2); x.stroke(); }
  return new THREE.CanvasTexture(c);
}
const pos = new Float32Array(N * 3), cor = new Float32Array(N * 3);
D.grupo.forEach((g, i) => cores[g].toArray(cor, i * 3));
const gPontos = new THREE.BufferGeometry();
gPontos.setAttribute("position", new THREE.BufferAttribute(pos, 3));
gPontos.setAttribute("color", new THREE.BufferAttribute(cor, 3));
const pontos = new THREE.Points(gPontos, new THREE.PointsMaterial({ size: 0.075, vertexColors: true, map: textura(false), alphaTest: 0.5, transparent: true }));
scene.add(pontos);
const posAnel = new Float32Array(N * 3);
const gAnel = new THREE.BufferGeometry(); gAnel.setAttribute("position", new THREE.BufferAttribute(posAnel, 3));
const aneis = new THREE.Points(gAnel, new THREE.PointsMaterial({ size: 0.13, color: 0xf3f1ea, map: textura(true), alphaTest: 0.5, transparent: true }));
scene.add(aneis);

// Trajetória mediana de cada grupo (tubo grosso)
D.medianas.forEach((m, g) => {
  const curva = new THREE.CatmullRomCurve3(m.map((p) => new THREE.Vector3(...p)));
  const tubo = new THREE.Mesh(new THREE.TubeGeometry(curva, 80, 0.022, 10, false),
    new THREE.MeshStandardMaterial({ color: cores[g], emissive: cores[g], emissiveIntensity: 0.35, roughness: 0.4 }));
  scene.add(tubo);
  const fim = new THREE.Mesh(new THREE.SphereGeometry(0.055, 20, 20), tubo.material); fim.position.copy(curva.getPoint(1)); scene.add(fim);
});
// Eixos discretos
const eixos = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(3.4, 3.4, 3.4)),
  new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.06 })); scene.add(eixos);
["CP1", "CP2", "CP3"].forEach((t, i) => { const s = rotulo3D(t, { tamanho: 0.14, cor: "#8f8c83" }); const p = [0, 0, 0]; p[i] = 1.85; s.position.set(...p); scene.add(s); });

// Posição no tempo t (contínuo): interpolação linear entre janelas
const estado = { t: 0 };
function atualizar() {
  const t = estado.t, j0 = Math.min(Math.floor(t), nJ - 1), j1 = Math.min(j0 + 1, nJ - 1), f = t - j0;
  for (let i = 0; i < N; i++) {
    const a = D.traj[i][j0], b = D.traj[i][j1];
    for (let k = 0; k < 3; k++) pos[i * 3 + k] = a[k] + (b[k] - a[k]) * f;
    const naUti = D.na_uti[i][Math.round(t)] === 1;
    for (let k = 0; k < 3; k++) posAnel[i * 3 + k] = naUti && visivel(i) ? pos[i * 3 + k] : 1e3;
  }
  gPontos.attributes.position.needsUpdate = true; gAnel.attributes.position.needsUpdate = true;
  $("#tempo").value = t;
}
let filtro = "ambos";
const visivel = (i) => filtro === "ambos" || String(D.grupo[i]) === filtro;
function aplicarFiltro() {
  D.grupo.forEach((g, i) => (visivel(i) ? cores[g] : new THREE.Color("#1a1d21")).toArray(cor, i * 3));
  gPontos.attributes.color.needsUpdate = true; atualizar();
}
segmentado($("#seg"), [["ambos", "Ambos"], ["0", "Sem UTI"], ["1", "UTI"]], "ambos", (v) => { filtro = v; aplicarFiltro(); });
$("#tempo").addEventListener("input", (e) => { gsap.killTweensOf(estado); estado.t = +e.target.value; atualizar(); });
let tl = null;
$("#tocar").addEventListener("click", () => {
  if (tl?.isActive()) { tl.pause(); return; }
  if (estado.t >= nJ - 1.001) estado.t = 0;
  tl = gsap.to(estado, { t: nJ - 1, duration: (nJ - 1 - estado.t) * 1.4, ease: "power1.inOut", onUpdate: atualizar });
});
$("#girar").addEventListener("click", () => (controls.autoRotate = !controls.autoRotate));
controls.autoRotateSpeed = 0.8;
passarMouse(cena, [pontos], (obj, i, e) => {
  if (i == null || !visivel(i)) return dica(null);
  const j = Math.round(estado.t);
  dica(`<b>Paciente ${D.ids[i]}</b> · ${D.janelas[j]}<br>${bolinha(cores[D.grupo[i]].getStyle())}${D.grupo[i] ? "vai para a UTI" : "nunca UTI"}${D.na_uti[i][j] ? " · <b>já na UTI</b>" : ""}`, e.clientX, e.clientY);
}, 0.05);
atualizar();
// Entrada: os pontos "nascem" do centro
gsap.from(estado, { t: 0, duration: 0 });
gsap.from(pontos.scale, { x: 0.01, y: 0.01, z: 0.01, duration: REDUZIR ? 0 : 1.4, ease: "expo.out" });
gsap.from(linhas.material, { opacity: 0, duration: 1.5, delay: 0.4 });
icones(); revelar();
"""
widget("05_trajetorias_3d", corpo, script, dados_traj, altura=600, three=True, titulo="Trajetórias 3D")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 10. Modelos, discriminação e calibração

**O que faz:** avalia os três modelos na coorte `0–2 h` (só passado), com validação cruzada 5 × 5. As
métricas são:

- **AUROC** — chance de o modelo ordenar corretamente um par (UTI, sem UTI);
- **AUPRC** — precisão média; a linha de base é a prevalência (~46 %), não 0,5;
- **Brier** — erro quadrático da probabilidade (menor é melhor; prever 0,46 para todos dá ≈ 0,249);
- **inclinação e intercepto de calibração** — ajuste logístico de `y ~ logit(p)`. O ideal é inclinação 1
  e intercepto 0. Inclinação abaixo de 1 indica probabilidades extremas demais (excesso de confiança).

Os intervalos de 95 % vêm de **bootstrap por paciente** (1000 reamostras) sobre as probabilidades
fora-da-dobra.

**Por que calibração importa:** um modelo pode ordenar bem (AUROC alta) e mesmo assim dizer "90 %"
quando a frequência real é 60 %. Para triagem, a probabilidade em si é usada como número, e precisa
ser honesta.

**Resultado esperado:**

| Modelo | AUROC [IC 95 %] | AUPRC | Brier | Inclinação |
|---|---|---|---|---|
| Gradient boosting | **0,753** [0,700; 0,804] | 0,705 | 0,203 | 0,70 |
| Random forest | 0,748 [0,693; 0,798] | 0,710 | **0,202** | **1,17** |
| Regressão logística | 0,704 [0,647; 0,756] | 0,660 | 0,224 | 0,41 |

**O que os dados mostraram:** a logística, que costuma ser a referência de calibração, aqui é a **pior**
calibrada. A inclinação de 0,41 indica probabilidades extremas demais. São 92 atributos correlacionados
para 353 pacientes, e mesmo com regularização o modelo linear superajusta. A random forest fica mais perto
de 1 (levemente conservadora). Os dois modelos de árvore empatam em AUROC, dentro do intervalo de
confiança um do outro. O widget alterna ROC, precisão-revocação e calibração, com *hover* em cada ponto.
""")
code(r'''
def bootstrap_ic(y, p, funcao, n=1000, seed=SEED):
    """IC 95 % por bootstrap de pacientes (reamostra pares y, p)."""
    g = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = g.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(funcao(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def calibracao(y, p):
    """(inclinação, intercepto) de calibração por regressão logística de y em logit(p)."""
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


OOF, AUCS, linhas_met = {}, {}, []
for nome, modelo in MODELOS.items():
    aucs, p = validar(modelo, X0, y0)
    OOF[nome], AUCS[nome] = p, aucs
    incl, inter = calibracao(y0, p)
    linhas_met.append({
        "modelo": nome, "AUROC": roc_auc_score(y0, p), "AUROC IC95": bootstrap_ic(y0, p, roc_auc_score),
        "AUPRC": average_precision_score(y0, p), "AUPRC IC95": bootstrap_ic(y0, p, average_precision_score),
        "Brier": brier_score_loss(y0, p), "inclinação": incl, "intercepto": inter,
    })
metricas = pd.DataFrame(linhas_met).set_index("modelo")
display(metricas.style.format({"AUROC": "{:.3f}", "AUPRC": "{:.3f}", "Brier": "{:.3f}", "inclinação": "{:.2f}", "intercepto": "{:+.2f}",
                               "AUROC IC95": lambda v: f"[{v[0]:.3f}; {v[1]:.3f}]", "AUPRC IC95": lambda v: f"[{v[0]:.3f}; {v[1]:.3f}]"}))

PRINCIPAL = metricas["AUROC"].idxmax()
print(f"Modelo principal (maior AUROC fora-da-dobra): {PRINCIPAL}")


def curvas(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    pre, rec, thr_pr = precision_recall_curve(y, p)
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    bins = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    sub = lambda a, k=120: a[np.unique(np.linspace(0, len(a) - 1, min(k, len(a))).astype(int))]  # reduz pontos
    return {"roc": np.column_stack([sub(fpr), sub(tpr), sub(np.clip(thr, 0, 1))]),
            "pr": np.column_stack([sub(rec[:-1]), sub(pre[:-1]), sub(thr_pr)]),
            "cal": bins[["p", "y", "n"]].to_numpy()}


dados_mod = {
    "modelos": list(MODELOS), "cores": [CORES_MODELO[m] for m in MODELOS], "prev": float(y0.mean()),
    "curvas": {m: curvas(y0.to_numpy(), OOF[m]) for m in MODELOS},
    "met": {m: {"auc": r.AUROC, "auc_ic": r["AUROC IC95"], "ap": r.AUPRC, "ap_ic": r["AUPRC IC95"], "brier": r.Brier,
                "incl": r["inclinação"], "inter": r.intercepto} for m, r in metricas.iterrows()},
    "principal": PRINCIPAL,
}

corpo = r"""
<div class="grid gap-3 lg:grid-cols-12">
  <section class="card p-6 lg:col-span-7" data-revelar>
    <div class="flex flex-wrap items-center justify-between gap-3">
      <p class="eyebrow flex items-center gap-2"><i data-lucide="brain-circuit" class="size-3.5"></i> Fora-da-dobra · 5 × 5</p>
      <div id="seg"></div>
    </div>
    <svg id="graf" class="mt-4 w-full overflow-visible" viewBox="0 0 460 360" role="img" aria-label="Curvas de desempenho dos modelos"></svg>
    <p id="legenda-graf" class="mt-2 text-xs text-bone-400"></p>
  </section>
  <section class="flex flex-col gap-3 lg:col-span-5">
    <div id="cartoes" class="grid gap-3"></div>
    <div class="card p-5 text-xs leading-relaxed text-bone-400" data-revelar>
      <i data-lucide="info" class="mb-2 size-4 text-signal"></i>
      Clique num cartão para destacar o modelo. IC 95 % por bootstrap de pacientes. A linha tracejada é o acaso (ROC),
      a prevalência (PR) ou a calibração perfeita.
    </div>
  </section>
</div>
"""

script = r"""
const svg = $("#graf"), W = 460, H = 360, m = { l: 44, r: 14, t: 12, b: 40 };
const x = escala(0, 1, m.l, W - m.r), y = escala(0, 1, H - m.b, m.t);
let foco = null, vista = "roc";
const CFG = {
  roc: { xl: "1 − especificidade (falsos positivos)", yl: "sensibilidade", ref: [[0, 0], [1, 1]],
         nota: "Cada ponto é um limiar de decisão. Quanto mais a curva sobe à esquerda, melhor o modelo ordena os pacientes." },
  pr: { xl: "revocação (sensibilidade)", yl: "precisão (VPP)", ref: () => [[0, D.prev], [1, D.prev]],
        nota: "Precisão: dos sinalizados, quantos de fato vão para a UTI. A linha tracejada é a prevalência." },
  cal: { xl: "probabilidade prevista (decil)", yl: "frequência observada de UTI", ref: [[0, 0], [1, 1]],
         nota: "Pontos acima da diagonal: o modelo subestima o risco; abaixo: superestima. Tamanho = pacientes no decil." },
};
function eixos() {
  [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
    svgEl("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: "rgba(255,255,255,.05)" }, svg);
    svgEl("text", { x: m.l - 8, y: y(t) + 3, "text-anchor": "end", class: "fill-bone-500 font-mono text-[9px]" }, svg).textContent = fmt(t, 2);
    svgEl("text", { x: x(t), y: H - m.b + 16, "text-anchor": "middle", class: "fill-bone-500 font-mono text-[9px]" }, svg).textContent = fmt(t, 2);
  });
  svgEl("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle", class: "fill-bone-400 text-[10px]" }, svg).textContent = CFG[vista].xl;
  svgEl("text", { x: 12, y: (m.t + H - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})`, class: "fill-bone-400 text-[10px]" }, svg).textContent = CFG[vista].yl;
}
function render() {
  svg.innerHTML = ""; eixos();
  const ref = typeof CFG[vista].ref === "function" ? CFG[vista].ref() : CFG[vista].ref;
  svgEl("line", { x1: x(ref[0][0]), y1: y(ref[0][1]), x2: x(ref[1][0]), y2: y(ref[1][1]), stroke: "rgba(255,255,255,.25)", "stroke-dasharray": "4 4" }, svg);
  const marcas = [];
  D.modelos.forEach((mod, k) => {
    const c = D.curvas[mod][vista], cor = D.cores[k], apagado = foco && foco !== mod;
    if (vista === "cal") {
      c.forEach(([p, o, n]) => { const ci = svgEl("circle", { cx: x(p), cy: y(o), r: 3 + Math.sqrt(n) * 0.6, fill: cor, opacity: apagado ? 0.08 : 0.75, stroke: "#07090b", "stroke-width": 2 }, svg);
        marcas.push({ ci, html: `${bolinha(cor)}<b>${mod}</b><br>previsto ${pct(p)} · observado <b>${pct(o)}</b> · n=${n}` });
        gsap.from(ci, { attr: { r: 0 }, duration: 0.5, delay: 0.2 + k * 0.1, ease: "back.out(2)" }); });
      const linha = svgEl("path", { d: c.map(([p, o], i) => `${i ? "L" : "M"}${x(p)},${y(o)}`).join(""), fill: "none", stroke: cor, "stroke-width": 1.5, opacity: apagado ? 0.08 : 0.6 }, svg);
      desenhar(linha, 0.9, k * 0.1);
    } else {
      const linha = svgEl("path", { d: c.map(([a, b], i) => `${i ? "L" : "M"}${x(a)},${y(b)}`).join(""), fill: "none", stroke: cor,
        "stroke-width": foco === mod ? 3 : 2, "stroke-linejoin": "round", opacity: apagado ? 0.1 : 1 }, svg);
      desenhar(linha, 1.1, k * 0.12);
    }
  });
  // Crosshair: ponto mais próximo do cursor (em X) em cada curva
  if (vista !== "cal") {
    const cruz = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "rgba(255,255,255,.3)", "stroke-dasharray": "3 3", opacity: 0 }, svg);
    const bolas = D.modelos.map((_, k) => svgEl("circle", { r: 4.5, fill: D.cores[k], stroke: "#07090b", "stroke-width": 2, opacity: 0 }, svg));
    const area = svgEl("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
    area.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect(), xv = Math.min(1, Math.max(0, ((e.clientX - r.left) / r.width * W - m.l) / (W - m.l - m.r)));
      cruz.setAttribute("x1", x(xv)); cruz.setAttribute("x2", x(xv)); cruz.setAttribute("opacity", 1);
      const linhas = D.modelos.map((mod, k) => {
        const c = D.curvas[mod][vista]; let best = c[0];
        c.forEach((pt) => { if (Math.abs(pt[0] - xv) < Math.abs(best[0] - xv)) best = pt; });
        bolas[k].setAttribute("cx", x(best[0])); bolas[k].setAttribute("cy", y(best[1])); bolas[k].setAttribute("opacity", foco && foco !== mod ? 0 : 1);
        return `${bolinha(D.cores[k])}${mod}: <b>${fmt(best[1], 2)}</b> <span style="opacity:.6">limiar ${fmt(best[2], 2)}</span>`;
      });
      dica(`<b>${vista === "roc" ? "FPR" : "revocação"} ≈ ${fmt(xv, 2)}</b><br>` + linhas.join("<br>"), e.clientX, e.clientY);
    });
    area.addEventListener("pointerleave", () => { cruz.setAttribute("opacity", 0); bolas.forEach((b) => b.setAttribute("opacity", 0)); dica(null); });
  } else {
    marcas.forEach(({ ci, html }) => { ci.addEventListener("pointermove", (e) => dica(html, e.clientX, e.clientY)); ci.addEventListener("pointerleave", () => dica(null)); });
  }
  $("#legenda-graf").textContent = CFG[vista].nota;
}
segmentado($("#seg"), [["roc", "ROC"], ["pr", "Precisão-revocação"], ["cal", "Calibração"]], "roc", (v) => { vista = v; render(); });

$("#cartoes").innerHTML = D.modelos.map((mod, k) => { const r = D.met[mod]; return `
  <button type="button" data-mod="${mod}" data-revelar class="card w-full p-5 text-left outline-none transition-colors hover:border-white/20 focus-visible:ring-2 focus-visible:ring-signal/70">
    <div class="flex items-center justify-between"><p class="flex items-center text-sm font-semibold text-bone-50">${bolinha(D.cores[k])}${mod}</p>
      ${mod === D.principal ? '<span class="rounded-full bg-signal/15 px-2 py-0.5 font-mono text-[10px] text-signal">principal</span>' : ""}</div>
    <div class="mt-3 grid grid-cols-4 gap-2 font-mono tabular-nums">
      <div><p class="text-lg text-bone-50" data-v="${r.auc}" data-c="3">0</p><p class="text-[10px] text-bone-500">AUROC</p></div>
      <div><p class="text-lg text-bone-50" data-v="${r.ap}" data-c="3">0</p><p class="text-[10px] text-bone-500">AUPRC</p></div>
      <div><p class="text-lg text-bone-50" data-v="${r.brier}" data-c="3">0</p><p class="text-[10px] text-bone-500">Brier</p></div>
      <div><p class="text-lg text-bone-50" data-v="${r.incl}" data-c="2">0</p><p class="text-[10px] text-bone-500">inclinação</p></div>
    </div>
    <p class="mt-2 font-mono text-[10px] text-bone-500">AUROC IC95 [${fmt(r.auc_ic[0], 3)}; ${fmt(r.auc_ic[1], 3)}] · intercepto ${fmt(r.inter, 2)}</p>
  </button>`; }).join("");
$$("[data-v]").forEach((el) => contar(el, +el.dataset.v, +el.dataset.c));
$$("[data-mod]").forEach((b) => b.addEventListener("click", () => {
  foco = foco === b.dataset.mod ? null : b.dataset.mod;
  $$("[data-mod]").forEach((o) => Motion.animate(o, { opacity: !foco || o.dataset.mod === foco ? 1 : 0.45 }, { duration: 0.25 }));
  render();
}));
icones(); revelar();
"""
widget("06_modelos_calibracao", corpo, script, dados_mod, altura=600, titulo="Modelos e calibração")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 11. O que o modelo usa — importância e superfície de risco 3D

**O que faz:**

1. **Importância por permutação agrupada:** em cada dobra de teste, embaralha juntas todas as colunas
   de uma família (por exemplo, todo o hemograma) e mede quanto a AUROC cai. Agrupar evita o problema
   das colunas correlacionadas: embaralhar só uma deixa a "gêmea" compensar, e as duas parecem inúteis.
2. **Importância por atributo** (as 12 maiores), com o mesmo procedimento coluna a coluna.
3. **Dependência parcial 2D** do modelo principal nos dois atributos contínuos mais importantes. É uma
   superfície 3D de risco médio, com cada paciente plotado na altura do seu risco fora-da-dobra.

**Por que:** importância **não é causalidade**. Ela diz o que o modelo usa para prever, não o que
causa a piora. A superfície mostra *como* o risco muda: um degrau num limiar, uma rampa suave ou uma
interação.

**Resultado esperado:** a **idade** domina sozinha: embaralhá-la derruba a AUROC em 0,10. Por família, vêm
depois o **hemograma** (0,069, puxado pelos linfócitos) e os **sinais vitais** (0,057). Gasometria
arterial e fígado contribuem quase nada nas primeiras 2 h, porque quase nunca foram medidos. A superfície
3D cruza idade × linfócitos: o risco sobe com a idade e com linfócitos baixos (linfopenia, marcador
conhecido de COVID grave).
""")
code(r'''
def importancia_permutacao(modelo, X, y, grupos: dict[str, list[str]], repeticoes=5, seed=SEED):
    """Queda média de AUROC ao embaralhar cada grupo de colunas nos dados de teste de cada dobra."""
    g = np.random.default_rng(seed)
    quedas = {k: [] for k in grupos}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = clone(modelo).fit(X.iloc[tr], y.iloc[tr])
        Xte, yte = X.iloc[te], y.iloc[te]
        base = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
        for nome, cols in grupos.items():
            for _ in range(repeticoes):
                Xp = Xte.copy()
                perm = g.permutation(len(Xp))
                Xp[cols] = Xp[cols].to_numpy()[perm]          # mesma permutação → preserva a correlação interna do grupo
                quedas[nome].append(base - roc_auc_score(yte, m.predict_proba(Xp)[:, 1]))
    return pd.DataFrame({"queda AUROC": {k: np.mean(v) for k, v in quedas.items()},
                         "dp": {k: np.std(v, ddof=1) for k, v in quedas.items()}}).sort_values("queda AUROC", ascending=False)


modelo_principal = MODELOS[PRINCIPAL]
grupos_fam = {}
for c in X0.columns:
    f = c.split(" · ", 1)[1] if c.startswith("NA · ") else familia_de(c)
    grupos_fam.setdefault(f, []).append(c)
imp_fam = importancia_permutacao(modelo_principal, X0, y0, grupos_fam)
display(imp_fam)

# Por atributo: só as colunas com alguma variação na coorte (as demais não podem importar)
variaveis = [c for c in X0.columns if X0[c].nunique() > 1]
imp_attr = importancia_permutacao(modelo_principal, X0, y0, {c: [c] for c in variaveis}, repeticoes=3).head(12)
display(imp_attr)

# Dependência parcial 2D nos dois contínuos mais importantes
continuas = [c for c in imp_attr.index if X0[c].nunique() >= 8][:2]   # idade (10 faixas) conta como contínua
f1, f2 = continuas
ajustado = clone(modelo_principal).fit(X0, y0)
grades = {c: np.unique(np.linspace(*np.nanpercentile(X0[c], [2, 98]), 28).round(4)) for c in (f1, f2)}
pdp = partial_dependence(ajustado, X0, [f1, f2], custom_values=grades, kind="average",
                         response_method="predict_proba", method="brute")    # probabilidade, não log-odds
grade1, grade2 = pdp["grid_values"]
superficie = pdp["average"][0]                                        # (len(grade1), len(grade2))
print(f"Superfície: {f1} × {f2} · risco médio de {superficie.min():.2f} a {superficie.max():.2f}")

ROTULOS_ATTR = {**{f"{a}_MEAN": NOMES_VITAIS[a] for a in VITAIS}, "IDADE_PCT": "Idade (percentil)", "AGE_ABOVE65": "Idade > 65",
                **{f"{a}_{s}": f"{NOMES_VITAIS[a]} ({s.lower()})" for a in VITAIS for s in ("MEDIAN", "MIN", "MAX", "DIFF", "DIFF_REL")}}
rotulo_attr = lambda c: ROTULOS_ATTR.get(c, c.replace("_MEDIAN", "").replace("_", " ").title() if not c.startswith("NA · ") else c)
dados_imp = {
    "familias": [[k, float(r["queda AUROC"]), float(r.dp)] for k, r in imp_fam.iterrows()],
    "atributos": [[rotulo_attr(k), float(r["queda AUROC"]), float(r.dp)] for k, r in imp_attr.iterrows()],
    "eixos": [rotulo_attr(f1), rotulo_attr(f2)],
    "g1": grade1, "g2": grade2, "z": superficie,
    # só pacientes com os dois atributos medidos (sem inventar posição para quem não tem o dado)
    "pontos": np.column_stack([X0[f1], X0[f2], OOF[PRINCIPAL], y0])[X0[[f1, f2]].notna().all(axis=1).to_numpy()].round(4),
    "ids": X0.index.to_numpy()[X0[[f1, f2]].notna().all(axis=1).to_numpy()], "modelo": PRINCIPAL,
}

corpo = r"""
<div class="grid gap-3 lg:grid-cols-12">
  <section class="card relative h-[560px] overflow-hidden lg:col-span-8" data-revelar>
    <div id="cena" class="absolute inset-0"></div>
    <div class="pointer-events-none absolute inset-x-0 top-0 flex items-start justify-between p-5">
      <div><p class="eyebrow flex items-center gap-2"><i data-lucide="mountain" class="size-3.5"></i> Superfície de risco · dependência parcial</p>
        <p class="mt-1 text-sm text-bone-200" id="titulo"></p></div>
      <div class="pointer-events-auto flex flex-col items-end gap-2">
        <div id="seg"></div>
        <label class="flex items-center gap-2 rounded-full border border-line bg-ink-950/70 px-3 py-1 text-[11px] text-bone-300 backdrop-blur">
          <input id="malha" type="checkbox" class="accent-signal"> malha</label>
      </div>
    </div>
    <div class="pointer-events-none absolute bottom-4 left-5 right-5 flex flex-wrap items-center justify-between gap-3 text-xs text-bone-300">
      <div class="flex items-center gap-2"><span>risco</span><span class="h-2 w-28 rounded-full" id="escala"></span><span id="faixa" class="font-mono text-[10px] text-bone-500"></span></div>
      <div class="flex gap-3"><span class="flex items-center gap-1.5"><span class="size-2.5 rounded-full bg-alta"></span>nunca UTI</span>
        <span class="flex items-center gap-1.5"><span class="size-2.5 rounded-full bg-uti"></span>foi para a UTI</span></div>
    </div>
  </section>
  <section class="card p-6 lg:col-span-4" data-revelar>
    <div class="flex items-center justify-between"><p class="eyebrow flex items-center gap-2"><i data-lucide="list-ordered" class="size-3.5"></i> Queda de AUROC ao embaralhar</p></div>
    <div class="mt-3" id="seg-imp"></div>
    <div id="lista" class="mt-4 space-y-2.5"></div>
    <p class="mt-4 text-[11px] leading-relaxed text-bone-500">Importância = quanto o modelo piora sem a informação. Não é efeito causal.</p>
  </section>
</div>
"""

script = r"""
const cena = cena3D($("#cena"), { posicao: [2.6, 2.3, 3.1], alvo: [0, 0.35, 0] });
const { scene } = cena;
$("#titulo").textContent = `${D.eixos[0]} × ${D.eixos[1]} · ${D.modelo}`;
const n1 = D.g1.length, n2 = D.g2.length;
const zs = D.z.flat(), zmin = Math.min(...zs), zmax = Math.max(...zs);
const zMax = Math.max(zmax, ...D.pontos.map((p) => p[2]));
const ALT = 1.4;  // altura do eixo de risco (0 → 1)
const sx = escala(D.g1[0], D.g1[n1 - 1], -1, 1), sz = escala(D.g2[0], D.g2[n2 - 1], -1, 1);
// Rampa sequencial de uma só cor (laranja), escura → clara, legível no fundo escuro
const rampa = (t) => new THREE.Color().lerpColors(new THREE.Color("#2a1408"), new THREE.Color("#ffc59a"), Math.pow(t, 0.85));
$("#escala").style.background = `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map((t) => rampa(t).getStyle()).join(",")})`;
$("#faixa").textContent = `${pct(zmin, 0)} → ${pct(zmax, 0)}`;

const geo = new THREE.PlaneGeometry(2, 2, n1 - 1, n2 - 1); geo.rotateX(-Math.PI / 2);
const P = geo.attributes.position, cores = new Float32Array(P.count * 3), alturaFinal = new Float32Array(P.count);
for (let i = 0; i < n2; i++) for (let j = 0; j < n1; j++) {
  const k = i * n1 + j, v = D.z[j][i];
  P.setX(k, sx(D.g1[j])); P.setZ(k, sz(D.g2[i])); alturaFinal[k] = v * ALT; P.setY(k, 0);
  rampa((v - zmin) / (zmax - zmin || 1)).toArray(cores, k * 3);
}
geo.setAttribute("color", new THREE.BufferAttribute(cores, 3));
const mat = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.6, metalness: 0.05, transparent: true, opacity: 0.92 });
const sup = new THREE.Mesh(geo, mat); scene.add(sup);
const fio = new THREE.LineSegments(new THREE.WireframeGeometry(geo), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.08 }));
fio.visible = false; scene.add(fio);
$("#malha").addEventListener("change", (e) => (fio.visible = e.target.checked));
// A superfície "sobe" do chão (GSAP), recalculando as normais para a luz acompanhar
const o = { t: 0 };
gsap.to(o, { t: 1, duration: REDUZIR ? 0 : 1.6, ease: "expo.out", delay: 0.2, onUpdate: () => {
  for (let k = 0; k < P.count; k++) P.setY(k, alturaFinal[k] * o.t);
  P.needsUpdate = true; geo.computeVertexNormals();
  fio.geometry.dispose(); fio.geometry = new THREE.WireframeGeometry(geo);
} });

// Pacientes: (atributo 1, atributo 2, risco fora-da-dobra)
const N = D.pontos.length, pos = new Float32Array(N * 3), cor = new Float32Array(N * 3);
const corG = [new THREE.Color(COR.alta), new THREE.Color(COR.uti)];
D.pontos.forEach(([a, b, r, g], i) => { pos.set([sx(Math.min(Math.max(a, D.g1[0]), D.g1[n1 - 1])), r * ALT, sz(Math.min(Math.max(b, D.g2[0]), D.g2[n2 - 1]))], i * 3); corG[g].toArray(cor, i * 3); });
const gp = new THREE.BufferGeometry(); gp.setAttribute("position", new THREE.BufferAttribute(pos, 3)); gp.setAttribute("color", new THREE.BufferAttribute(cor, 3));
const c = document.createElement("canvas"); c.width = c.height = 64; const x2 = c.getContext("2d"); x2.arc(32, 32, 26, 0, Math.PI * 2); x2.fillStyle = "#fff"; x2.fill();
const pts = new THREE.Points(gp, new THREE.PointsMaterial({ size: 0.06, vertexColors: true, map: new THREE.CanvasTexture(c), alphaTest: 0.5 }));
scene.add(pts);
segmentado($("#seg"), [["ambos", "Superfície + pacientes"], ["sup", "Só superfície"], ["pac", "Só pacientes"]], "ambos", (v) => {
  gsap.to(mat, { opacity: v === "pac" ? 0.06 : 0.92, duration: 0.4 }); pts.visible = v !== "sup";
});
// Eixos e rótulos
const caixa = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(2, ALT, 2).translate(0, ALT / 2, 0)),
  new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.07 })); scene.add(caixa);
const r1 = rotulo3D(D.eixos[0] + " →", { tamanho: 0.11 }); r1.position.set(0, -0.08, 1.25); scene.add(r1);
const r2 = rotulo3D(D.eixos[1] + " →", { tamanho: 0.11 }); r2.position.set(1.3, -0.08, 0); r2.center.set(0, 0.5); scene.add(r2);
[0, 0.5, 1].forEach((v) => { const s = rotulo3D(pct(v, 0), { tamanho: 0.09, cor: "#6f6c65" }); s.position.set(-1.12, v * ALT, -1.05); scene.add(s); });
passarMouse(cena, [pts, sup], (obj, i, e, hit) => {
  if (!obj) return dica(null);
  if (obj === pts) { const [a, b, r, g] = D.pontos[i];
    return dica(`<b>Paciente ${D.ids[i]}</b><br>${D.eixos[0]}: ${fmt(a, 2)} · ${D.eixos[1]}: ${fmt(b, 2)}<br>${bolinha(corG[g].getStyle())}risco fora-da-dobra <b>${pct(r)}</b> · ${g ? "foi para a UTI" : "nunca UTI"}`, e.clientX, e.clientY); }
  dica(`superfície: risco médio <b>${pct(hit.point.y / ALT)}</b><br><span style="opacity:.6">média sobre os demais atributos</span>`, e.clientX, e.clientY);
}, 0.04);

// Lista de importâncias (famílias ou atributos) com barras e erro
const listas = { fam: D.familias, attr: D.atributos };
function lista(qual) {
  const L = listas[qual], mx = Math.max(...L.map((l) => l[1] + l[2]), 0.01);
  $("#lista").innerHTML = L.map(([n, v, dp]) => `<div class="text-xs"><div class="mb-1 flex justify-between gap-2"><span class="truncate text-bone-200">${n}</span>
    <span class="font-mono tabular-nums text-bone-400">${v >= 0 ? "+" : ""}${fmt(v, 3)}</span></div>
    <div class="relative h-2 rounded-full bg-white/[0.05]"><div class="b absolute inset-y-0 left-0 rounded-full bg-signal/80" style="width:0" data-w="${Math.max(0, v) / mx * 100}"></div>
    <div class="absolute top-1/2 h-px -translate-y-1/2 bg-bone-300" style="left:${Math.max(0, v - dp) / mx * 100}%;width:${(Math.min(mx, v + dp) - Math.max(0, v - dp)) / mx * 100}%"></div></div></div>`).join("");
  $$("#lista .b").forEach((b, i) => Motion.animate(b, { width: b.dataset.w + "%" }, { delay: i * 0.04, type: "spring", stiffness: 90, damping: 18 }));
}
segmentado($("#seg-imp"), [["fam", "Por família"], ["attr", "Top 12 atributos"]], "fam", lista);
icones(); revelar();
"""
widget("07_superficie_risco", corpo, script, dados_imp, altura=600, three=True, titulo="Superfície de risco")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 12. Incerteza: quando o modelo deveria dizer "não sei"

Duas ferramentas complementares, ambas fora-da-dobra:

**12.1 Ensemble por bootstrap.** Em cada dobra de treino, o modelo principal é treinado 40 vezes em
reamostras com reposição. Para cada paciente de teste saem 40 riscos: a **média** é a previsão, e o
**desvio-padrão** e o intervalo de 5 % a 95 % medem a incerteza *do modelo*, a instabilidade que vem de
ter poucos dados parecidos com aquele paciente.

**12.2 Predição conformal (Mondrian, por classe).** Em cada dobra, separa 30 % do treino para
**calibração conformal**. Para uma taxa de erro α, o método devolve um **conjunto** de rótulos por
paciente — `{UTI}`, `{sem UTI}` ou `{UTI, sem UTI}` (ambíguo) — com a garantia de que o rótulo
verdadeiro está no conjunto em pelo menos 1 − α dos casos de **cada classe**. A garantia vale sem
suposições sobre o modelo, só a de que os pacientes sejam trocáveis (o que falha se a população mudar).

**Por que:** a probabilidade pontual de 55 % parece uma resposta. O conjunto `{UTI, sem UTI}` diz o que
ela realmente é: o modelo não consegue separar este caso com a confiabilidade pedida. A pergunta
clínica deixa de ser "qual o risco?" e passa a ser **"posso confiar nesta previsão?"**.

**Resultado esperado:**
- **Ensemble:** desvio-padrão mediano de 0,13 entre os 40 modelos. A largura mediana do intervalo de 5 %
  a 95 % é de **40 pontos percentuais**: o mesmo paciente pode receber 35 % ou 75 % conforme a amostra de
  treino.
- **Conformal:** com α = 10 %, a cobertura observada é de 96 % (97 % UTI, 95 % sem UTI). É conservadora,
  porque os conjuntos de calibração são pequenos. **78 % dos pacientes recebem o conjunto ambíguo**
  `{UTI, sem UTI}`: com essa exigência de confiança, o modelo só se compromete com 1 em cada 5 pacientes.
  Com α = 20 %, o ambíguo cai para 42 %.
- **Surpresa:** mais famílias ausentes significam **menos** incerteza (Spearman ρ = −0,51). Sem exames, as
  árvores veem sempre o mesmo padrão "não medido" e decidem quase só pela idade, o que é estável entre as
  reamostras. A instabilidade aparece em quem **tem** exames, com valores raros ou extremos. Uma previsão
  estável não é necessariamente bem informada.

O widget 3D cruza risco, incerteza e ausências.
""")
code(r'''
B = 40
base_ens = clone(modelo_principal)
if "randomforestclassifier" in base_ens.get_params():
    base_ens.set_params(randomforestclassifier__n_estimators=150)    # 40 × 5 florestas: menos árvores, mesmo comportamento
amostras = np.zeros((len(y0), B))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X0, y0):
    g = np.random.default_rng(SEED + te[0])
    for b in range(B):
        idx = g.choice(tr, len(tr), replace=True)
        amostras[te, b] = clone(base_ens).fit(X0.iloc[idx], y0.iloc[idx]).predict_proba(X0.iloc[te])[:, 1]
risco_med, risco_dp = amostras.mean(1), amostras.std(1)
risco_p5, risco_p95 = np.percentile(amostras, [5, 95], axis=1)
n_ausentes = X0[[c for c in X0.columns if c.startswith("NA · ")]].sum(axis=1).to_numpy()
rho, p_rho = stats.spearmanr(n_ausentes, risco_dp)
print(f"Ensemble: AUROC da média = {roc_auc_score(y0, risco_med):.3f} · desvio-padrão mediano = {np.median(risco_dp):.3f} "
      f"· largura mediana do intervalo 5–95 % = {np.median(risco_p95 - risco_p5):.3f}")
print(f"Incerteza × nº de famílias ausentes: Spearman ρ = {rho:.2f} (p = {p_rho:.2g})")

# Predição conformal Mondrian (limiar por classe), dentro da validação cruzada
ALFAS = np.round(np.arange(0.05, 0.305, 0.01), 2)
conjuntos = {a: np.zeros((len(y0), 2), dtype=bool) for a in ALFAS}
y_arr = y0.to_numpy()
for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X0, y0):
    tr_fit, cal = train_test_split(tr, test_size=0.3, stratify=y_arr[tr], random_state=SEED)
    m = clone(modelo_principal).fit(X0.iloc[tr_fit], y0.iloc[tr_fit])
    pc, pt = m.predict_proba(X0.iloc[cal]), m.predict_proba(X0.iloc[te])
    for a in ALFAS:
        for c in (0, 1):
            s = 1 - pc[y_arr[cal] == c, c]                               # não-conformidade da classe c
            nivel = min(1.0, np.ceil((len(s) + 1) * (1 - a)) / len(s))
            conjuntos[a][te, c] = (1 - pt[:, c]) <= np.quantile(s, nivel, method="higher")


def resumo_conformal(a):
    cj = conjuntos[a]
    cobre = cj[np.arange(len(y_arr)), y_arr]
    tamanho = cj.sum(1)
    return {"alfa": float(a), "cobertura": float(cobre.mean()), "cob_uti": float(cobre[y_arr == 1].mean()),
            "cob_sem": float(cobre[y_arr == 0].mean()), "so_uti": float(((tamanho == 1) & cj[:, 1]).mean()),
            "so_sem": float(((tamanho == 1) & cj[:, 0]).mean()), "ambos": float((tamanho == 2).mean()), "vazio": float((tamanho == 0).mean())}


tab_conf = pd.DataFrame([resumo_conformal(a) for a in ALFAS]).set_index("alfa")
display(tab_conf.loc[[0.05, 0.1, 0.2, 0.3]].style.format("{:.1%}"))
codigo_conj = {a: (conjuntos[a][:, 0] * 1 + conjuntos[a][:, 1] * 2) for a in ALFAS}   # 0 vazio, 1 sem, 2 UTI, 3 ambos

dados_inc = {
    "pontos": np.column_stack([risco_med, risco_dp, n_ausentes, y_arr, risco_p5, risco_p95]).round(4),
    "ids": X0.index.to_numpy(), "alfas": ALFAS, "resumo": [resumo_conformal(a) for a in ALFAS],
    "conj": [codigo_conj[a] for a in ALFAS], "dp_max": float(risco_dp.max()), "rho": float(rho), "modelo": PRINCIPAL,
}

corpo = r"""
<div class="grid gap-3 lg:grid-cols-12">
  <section class="card relative h-[560px] overflow-hidden lg:col-span-8" data-revelar>
    <div id="cena" class="absolute inset-0"></div>
    <div class="pointer-events-none absolute inset-x-0 top-0 flex flex-wrap items-start justify-between gap-3 p-5">
      <div><p class="eyebrow flex items-center gap-2"><i data-lucide="sigma" class="size-3.5"></i> Nuvem de incerteza</p>
        <p class="mt-1 text-sm text-bone-200">x = risco médio · y = desvio entre 40 modelos · z = famílias sem dado</p></div>
      <div class="pointer-events-auto" id="seg"></div>
    </div>
    <div id="leg" class="pointer-events-none absolute bottom-4 left-5 flex flex-wrap gap-3 text-xs text-bone-300"></div>
  </section>
  <section class="card flex flex-col gap-5 p-6 lg:col-span-4" data-revelar>
    <div><p class="eyebrow flex items-center gap-2"><i data-lucide="shield-check" class="size-3.5"></i> Predição conformal</p>
      <div class="mt-4 flex items-baseline justify-between"><label for="alfa" class="text-sm text-bone-200">taxa de erro aceita α</label>
        <span class="font-mono text-lg tabular-nums text-bone-50" id="alfa-v"></span></div>
      <input id="alfa" type="range" min="0" step="1" class="mt-2 w-full" aria-label="alfa"></div>
    <div class="space-y-3" id="cob"></div>
    <div><p class="mb-2 text-xs text-bone-400">Composição dos conjuntos</p>
      <div class="flex h-3 gap-[2px] overflow-hidden rounded-full" id="comp"></div>
      <div class="mt-2 grid grid-cols-2 gap-1 text-[11px] text-bone-300" id="comp-leg"></div></div>
    <p class="mt-auto text-[11px] leading-relaxed text-bone-500" id="nota"></p>
  </section>
</div>
"""

script = r"""
const cena = cena3D($("#cena"), { posicao: [2.8, 2.0, 3.2], alvo: [0, 0.6, 0] });
const { scene } = cena;
const N = D.pontos.length, ALT = 1.5, maxNa = Math.max(...D.pontos.map((p) => p[2]), 1);
const X = (r) => r * 2 - 1, Y = (s) => (s / D.dp_max) * ALT, Z = (n) => (n / maxNa) * 2 - 1;
const CONJ = { 0: ["vazio", "#6f6c65"], 1: ["{sem UTI}", COR.alta], 2: ["{UTI}", COR.uti], 3: ["{UTI, sem UTI}", "#f3f1ea"] };
// Pontos como pequenas esferas instanciadas (mais legíveis que sprites para 3D)
const geo = new THREE.SphereGeometry(0.028, 12, 12);
const inst = new THREE.InstancedMesh(geo, new THREE.MeshStandardMaterial({ roughness: 0.4 }), N);
const dummy = new THREE.Object3D();
D.pontos.forEach(([r, s, n], i) => { dummy.position.set(X(r), Y(s), Z(n) + (Math.random() - 0.5) * 0.06); dummy.updateMatrix(); inst.setMatrixAt(i, dummy.matrix); });
scene.add(inst);
// Barras de intervalo 5–95 % (linhas horizontais no eixo do risco)
const seg = [];
D.pontos.forEach(([r, s, n, g, p5, p95], i) => { const m = new THREE.Matrix4(); inst.getMatrixAt(i, m); const p = new THREE.Vector3().setFromMatrixPosition(m);
  seg.push(X(p5), p.y, p.z, X(p95), p.y, p.z); });
const gI = new THREE.BufferGeometry(); gI.setAttribute("position", new THREE.Float32BufferAttribute(seg, 3));
const intervalos = new THREE.LineSegments(gI, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.07 })); scene.add(intervalos);
const caixa = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(2, ALT, 2).translate(0, ALT / 2, 0)),
  new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.07 })); scene.add(caixa);
const l1 = rotulo3D("risco médio →", { tamanho: 0.1 }); l1.position.set(0, -0.08, 1.2); scene.add(l1);
const l2 = rotulo3D("incerteza ↑", { tamanho: 0.1 }); l2.position.set(-1.15, ALT + 0.1, 1); scene.add(l2);
const l3 = rotulo3D("famílias ausentes →", { tamanho: 0.1 }); l3.position.set(1.25, -0.08, 0); l3.center.set(0, 0.5); scene.add(l3);
gsap.from(inst.scale, { x: 0.01, y: 0.01, z: 0.01, duration: REDUZIR ? 0 : 1.3, ease: "expo.out" });

let modo = "desfecho", ia = D.alfas.findIndex((a) => Math.abs(a - 0.1) < 1e-6);
function colorir() {
  const conj = D.conj[ia];
  D.pontos.forEach((p, i) => inst.setColorAt(i, new THREE.Color(modo === "desfecho" ? (p[3] ? COR.uti : COR.alta) : CONJ[conj[i]][1])));
  inst.instanceColor.needsUpdate = true;
  $("#leg").innerHTML = modo === "desfecho"
    ? `<span class="flex items-center gap-1.5"><span class="size-2.5 rounded-full bg-alta"></span>nunca UTI</span><span class="flex items-center gap-1.5"><span class="size-2.5 rounded-full bg-uti"></span>foi para a UTI</span>`
    : [1, 2, 3, 0].map((k) => `<span class="flex items-center gap-1.5"><span class="size-2.5 rounded-full" style="background:${CONJ[k][1]}"></span>${CONJ[k][0]}</span>`).join("");
}
segmentado($("#seg"), [["desfecho", "Cor: desfecho"], ["conj", "Cor: conjunto conformal"]], "desfecho", (v) => { modo = v; colorir(); });
passarMouse(cena, [inst], (obj, i, e) => {
  if (i == null) return dica(null);
  const [r, s, n, g, p5, p95] = D.pontos[i];
  dica(`<b>Paciente ${D.ids[i]}</b> · ${g ? "foi para a UTI" : "nunca UTI"}<br>risco ${pct(r)} <span style="opacity:.6">[${pct(p5)}; ${pct(p95)}]</span><br>
    desvio entre modelos ${fmt(s, 3)} · ${n} famílias sem dado<br>conjunto (α=${fmt(D.alfas[ia], 2)}): <b>${CONJ[D.conj[ia][i]][0]}</b>`, e.clientX, e.clientY);
});

// Painel conformal
const alfa = $("#alfa"); alfa.max = D.alfas.length - 1; alfa.value = ia;
const barras = [["cobertura", "cobertura geral", "#f3f1ea"], ["cob_uti", "cobertura · UTI", COR.uti], ["cob_sem", "cobertura · sem UTI", COR.alta]];
$("#cob").innerHTML = barras.map(([k, rot, c]) => `<div><div class="mb-1 flex justify-between text-xs"><span class="text-bone-300">${rot}</span>
  <span class="font-mono tabular-nums text-bone-100" data-t="${k}"></span></div><div class="relative h-2 rounded-full bg-white/[0.06]">
  <div class="absolute inset-y-0 left-0 rounded-full" data-b="${k}" style="width:0;background:${c}"></div>
  <div class="absolute -top-1 -bottom-1 w-px bg-signal" data-alvo></div></div></div>`).join("");
const comp = [["so_sem", "{sem UTI}", COR.alta], ["so_uti", "{UTI}", COR.uti], ["ambos", "ambíguo", "#cfccc2"], ["vazio", "vazio", "#4e4c47"]];
$("#comp").innerHTML = comp.map(([k, , c]) => `<div data-c="${k}" style="background:${c};flex-grow:0"></div>`).join("");
function painel() {
  const R = D.resumo[ia];
  $("#alfa-v").textContent = `${fmt(D.alfas[ia], 2)} → alvo ${pct(1 - D.alfas[ia], 0)}`;
  barras.forEach(([k]) => { $(`[data-t="${k}"]`).textContent = pct(R[k]); Motion.animate($(`[data-b="${k}"]`), { width: (R[k] * 100).toFixed(1) + "%" }, { type: "spring", stiffness: 140, damping: 20 }); });
  $$("[data-alvo]").forEach((el) => (el.style.left = ((1 - D.alfas[ia]) * 100).toFixed(1) + "%"));
  comp.forEach(([k]) => Motion.animate($(`[data-c="${k}"]`), { flexGrow: R[k] }, { type: "spring", stiffness: 140, damping: 22 }));
  $("#comp-leg").innerHTML = comp.map(([k, rot, c]) => `<span class="flex items-center gap-1.5">${bolinha(c)}${rot} <b class="ml-auto font-mono">${pct(R[k], 0)}</b></span>`).join("");
  $("#nota").innerHTML = `Com α = ${fmt(D.alfas[ia], 2)}, <b class="text-bone-100">${pct(R.ambos, 0)}</b> dos pacientes recebem o conjunto ambíguo:
    o modelo não separa esses casos com a confiança pedida. Correlação incerteza × ausências: ρ = ${fmt(D.rho, 2)}.`;
  if (modo === "conj") colorir();
}
alfa.addEventListener("input", (e) => { ia = +e.target.value; painel(); });
colorir(); painel(); icones(); revelar();
"""
widget("08_incerteza_conformal", corpo, script, dados_inc, altura=600, three=True, titulo="Incerteza e predição conformal")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 13. Curva de decisão: o modelo ajuda na prática?

**O que faz:** calcula o **benefício líquido** (Vickers & Elkin, 2006) de cada modelo para limiares de
risco entre 5 % e 80 %:

$$\text{BL}(t) = \frac{VP}{n} - \frac{FP}{n}\cdot\frac{t}{1-t}$$

e compara com as duas estratégias sem modelo: **tratar todos** como alto risco e **não tratar ninguém**
(BL = 0). O limiar `t` traduz uma preferência clínica: escolher 20 % equivale a dizer "aceito 4 alarmes
falsos para pegar 1 paciente que de fato iria para a UTI".

**Por que:** AUROC não diz se vale a pena usar o modelo. A curva de decisão diz em **quais limiares** o
modelo supera as estratégias triviais. O widget mostra, para o limiar escolhido, o que acontece com 100
pacientes: verdadeiros e falsos positivos e negativos.

**Resultado esperado:** com prevalência de 46 %, "tratar todos" é difícil de bater em limiares baixos. O
gradient boosting supera as duas estratégias triviais entre **17 % e 71 %**, a faixa em que um alerta
precoce faria sentido.
""")
code(r'''
LIMIARES = np.round(np.arange(0.05, 0.805, 0.01), 2)
n = len(y_arr)


def beneficio(p, t):
    pos = p >= t
    vp, fp = (pos & (y_arr == 1)).sum(), (pos & (y_arr == 0)).sum()
    return vp / n - fp / n * t / (1 - t)


curva_dec = {m: [beneficio(OOF[m], t) for t in LIMIARES] for m in MODELOS}
todos = [y_arr.mean() - (1 - y_arr.mean()) * t / (1 - t) for t in LIMIARES]
contagens = []
for t in LIMIARES:
    pos = OOF[PRINCIPAL] >= t
    contagens.append([int((pos & (y_arr == 1)).sum()), int((pos & (y_arr == 0)).sum()),
                      int((~pos & (y_arr == 0)).sum()), int((~pos & (y_arr == 1)).sum())])
melhor = {m: LIMIARES[np.argmax(np.array(curva_dec[m]) - np.maximum(todos, 0))] for m in MODELOS}
faixa_util = LIMIARES[np.array(curva_dec[PRINCIPAL]) > np.maximum(np.array(todos), 0) + 0.005]
print(f"{PRINCIPAL}: supera tratar todos/ninguém (margem > 0,005) em "
      + (f"{faixa_util.min():.0%} a {faixa_util.max():.0%}" if len(faixa_util) else "nenhum limiar"))

dados_dec = {"limiares": LIMIARES, "curvas": curva_dec, "todos": todos, "modelos": list(MODELOS),
             "cores": [CORES_MODELO[m] for m in MODELOS], "contagens": contagens, "principal": PRINCIPAL, "n": n}

corpo = r"""
<div class="grid gap-3 lg:grid-cols-12">
  <section class="card p-6 lg:col-span-7" data-revelar>
    <p class="eyebrow flex items-center gap-2"><i data-lucide="scale" class="size-3.5"></i> Benefício líquido × limiar</p>
    <svg id="graf" class="mt-4 w-full overflow-visible" viewBox="0 0 460 300" role="img" aria-label="Curva de decisão"></svg>
    <div class="mt-3 flex items-center gap-4">
      <label for="lim" class="shrink-0 text-sm text-bone-200">limiar</label>
      <input id="lim" type="range" min="0" step="1" class="w-full" aria-label="limiar de risco">
      <span id="lim-v" class="w-24 shrink-0 text-right font-mono text-lg tabular-nums text-bone-50"></span>
    </div>
    <p id="trade" class="mt-2 text-xs text-bone-400"></p>
  </section>
  <section class="card p-6 lg:col-span-5" data-revelar>
    <p class="eyebrow flex items-center gap-2"><i data-lucide="users" class="size-3.5"></i> A cada 100 pacientes · <span id="pm"></span></p>
    <div id="pontos" class="mt-4 grid grid-cols-10 gap-1.5"></div>
    <div id="quad" class="mt-5 grid grid-cols-2 gap-2"></div>
  </section>
</div>
"""

script = r"""
const svg = $("#graf"), W = 460, H = 300, m = { l: 46, r: 12, t: 10, b: 34 };
const L = D.limiares, todas = [...Object.values(D.curvas).flat(), ...D.todos];
const ymax = Math.max(...todas) + 0.02, ymin = -0.05;
const x = escala(L[0], L[L.length - 1], m.l, W - m.r), y = escala(ymin, ymax, H - m.b, m.t);
[0, 0.1, 0.2, 0.3, 0.4, 0.5].filter((v) => v <= ymax).forEach((v) => { svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v ? "rgba(255,255,255,.05)" : "rgba(255,255,255,.2)" }, svg);
  svgEl("text", { x: m.l - 8, y: y(v) + 3, "text-anchor": "end", class: "fill-bone-500 font-mono text-[9px]" }, svg).textContent = fmt(v, 1); });
[0.1, 0.2, 0.4, 0.6, 0.8].forEach((t) => svgEl("text", { x: x(t), y: H - m.b + 16, "text-anchor": "middle", class: "fill-bone-500 font-mono text-[9px]" }, svg).textContent = pct(t, 0));
svgEl("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", class: "fill-bone-400 text-[10px]" }, svg).textContent = "limiar de risco para agir";
svgEl("text", { x: 12, y: H / 2, transform: `rotate(-90 12 ${H / 2})`, "text-anchor": "middle", class: "fill-bone-400 text-[10px]" }, svg).textContent = "benefício líquido";
const caminho = (v) => v.map((b, i) => `${i ? "L" : "M"}${x(L[i])},${y(Math.max(b, ymin))}`).join("");
const pTodos = svgEl("path", { d: caminho(D.todos), fill: "none", stroke: "#8f8c83", "stroke-width": 1.5, "stroke-dasharray": "5 4" }, svg);
svgEl("text", { x: x(0.07), y: y(D.todos[2]) - 8, class: "fill-bone-400 text-[10px]" }, svg).textContent = "tratar todos";
svgEl("text", { x: W - m.r, y: y(0) - 6, "text-anchor": "end", class: "fill-bone-400 text-[10px]" }, svg).textContent = "ninguém";
D.modelos.forEach((mod, k) => desenhar(svgEl("path", { d: caminho(D.curvas[mod]), fill: "none", stroke: D.cores[k], "stroke-width": mod === D.principal ? 2.6 : 1.6,
  opacity: mod === D.principal ? 1 : 0.55, "stroke-linejoin": "round" }, svg), 1.2, 0.1 * k));
const marca = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "#8ef0c8", "stroke-width": 1.5 }, svg);
const bola = svgEl("circle", { r: 5, fill: "#07090b", stroke: "#8ef0c8", "stroke-width": 2 }, svg);
const legenda = svgEl("g", {}, svg);
D.modelos.forEach((mod, k) => { svgEl("rect", { x: W - 170, y: m.t + 4 + k * 15, width: 10, height: 3, rx: 1.5, fill: D.cores[k] }, legenda);
  svgEl("text", { x: W - 155, y: m.t + 8 + k * 15, class: "fill-bone-300 text-[10px]" }, legenda).textContent = mod; });

// 100 pacientes (grade de pontos) — a cor de cada ponto muda com o limiar
$("#pm").textContent = D.principal;
const TIPOS = [["VP", "UTI sinalizada", COR.uti, "verdadeiro positivo"], ["FP", "alarme falso", "#f2b38f", "falso positivo"],
               ["VN", "sem UTI, não sinalizado", COR.alta, "verdadeiro negativo"], ["FN", "UTI não sinalizada", "#4e4c47", "falso negativo"]];
const pontos = Array.from({ length: 100 }, () => { const d = document.createElement("div"); d.className = "aspect-square rounded-full"; $("#pontos").append(d); return d; });
$("#quad").innerHTML = TIPOS.map(([k, rot, c, longo]) => `<div class="rounded-2xl border border-line p-3"><div class="flex items-center gap-2 text-[11px] text-bone-400">${bolinha(c)}${longo}</div>
  <p class="mt-1 font-mono text-2xl tabular-nums text-bone-50" data-q="${k}">0</p><p class="text-[10px] text-bone-500">${rot} · de ${D.n}</p></div>`).join("");
const atual = { VP: 0, FP: 0, VN: 0, FN: 0 };
const lim = $("#lim"); lim.max = L.length - 1; lim.value = L.findIndex((t) => Math.abs(t - 0.3) < 1e-6);
function atualizar() {
  const i = +lim.value, t = L[i], c = D.contagens[i];
  $("#lim-v").textContent = pct(t, 0);
  gsap.to(marca, { attr: { x1: x(t), x2: x(t) }, duration: 0.25 });
  gsap.to(bola, { attr: { cx: x(t), cy: y(Math.max(D.curvas[D.principal][i], ymin)) }, duration: 0.25 });
  TIPOS.forEach(([k], j) => { const o = { v: atual[k] }; gsap.to(o, { v: c[j], duration: 0.4, onUpdate: () => ($(`[data-q="${k}"]`).textContent = Math.round(o.v)) }); atual[k] = c[j]; });
  // distribui 100 pontos proporcionalmente (maiores restos)
  const brutos = c.map((v) => (v / D.n) * 100), base = brutos.map(Math.floor);
  let resto = 100 - base.reduce((a, b) => a + b, 0);
  brutos.map((v, j) => [v - base[j], j]).sort((a, b) => b[0] - a[0]).slice(0, resto).forEach(([, j]) => base[j]++);
  let k = 0;
  base.forEach((q, j) => { for (let r = 0; r < q; r++) { const el = pontos[k++]; if (el.dataset.t !== String(j)) { el.dataset.t = j;
    Motion.animate(el, { backgroundColor: TIPOS[j][2], scale: [0.6, 1] }, { duration: 0.35, delay: k * 0.003 }); } } });
  const odds = t / (1 - t);
  $("#trade").innerHTML = `Agir a partir de ${pct(t, 0)} = aceitar até <b class="text-bone-100">${fmt(1 / odds, 1)}</b> alarmes falsos por paciente grave detectado.
    BL do modelo: <b class="text-bone-100">${fmt(D.curvas[D.principal][i], 3)}</b> · tratar todos: ${fmt(D.todos[i], 3)}.`;
}
lim.addEventListener("input", atualizar);
atualizar(); icones(); revelar();
"""
widget("09_curva_decisao", corpo, script, dados_dec, altura=560, titulo="Curva de decisão")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 14. Robustez: subgrupos e horizonte de previsão

**O que faz:**

1. **Subgrupos** — AUROC (IC 95 % por bootstrap), prevalência e **calibração no agregado** (risco médio
   previsto − frequência observada) do modelo principal em: idade acima/abaixo de 65, os dois valores de
   `GENDER`, hipertensão e imunossupressão.
2. **Horizonte** — repete a tarefa nas janelas `2–4`, `4–6` e `6–12 h`. Em cada janela entram os
   pacientes ainda fora da UTI, com tudo o que foi medido até ali. A pergunta é como o desempenho evolui
   à medida que se espera mais.

**Por que:** um modelo pode ter boa AUROC média e falhar num grupo, o que é um problema de equidade. O
dataset não informa qual valor de `GENDER` é masculino ou feminino, e o notebook não adivinha. No
horizonte, dois efeitos se opõem: esperar dá **mais** dados por paciente, mas os pacientes que restam são
os **mais difíceis**, porque os graves óbvios já foram para a UTI.

**Resultado esperado:**
- **Dentro** de cada faixa de idade a AUROC é menor que no geral (0,71 até 65 anos, 0,68 acima). Não é
  falha: a idade é o principal preditor, e dentro de uma faixa ela quase não varia.
- **Hipertensos** (n = 68) têm a pior AUROC (0,62), com IC de 0,46 a 0,76, largo demais para concluir.
- A calibração no agregado fica dentro de ±3 pontos percentuais em todos os subgrupos.
- **Horizonte:** a AUROC fica estável entre 0,74 e 0,77, da janela 0–2 h até 6–12 h, enquanto a
  prevalência cai de 46 % para 26 %. Os dois efeitos se compensam.
""")
code(r'''
def avaliar_subgrupo(mascara, rotulo):
    yy, pp = y_arr[mascara], OOF[PRINCIPAL][mascara]
    if len(np.unique(yy)) < 2 or mascara.sum() < 20:
        return None
    ic = bootstrap_ic(yy, pp, roc_auc_score, n=600)
    return {"grupo": rotulo, "n": int(mascara.sum()), "prev": float(yy.mean()), "auc": float(roc_auc_score(yy, pp)),
            "ic": [float(ic[0]), float(ic[1])], "cal": float(pp.mean() - yy.mean())}


demog = bruto[bruto["JANELA_IDX"] == 0].set_index(ID).loc[X0.index]
recortes = [("Todos", np.ones(len(y_arr), bool)),
            ("Idade ≤ 65", demog["AGE_ABOVE65"].to_numpy() == 0), ("Idade > 65", demog["AGE_ABOVE65"].to_numpy() == 1),
            ("GENDER = 0", demog["GENDER"].to_numpy() == 0), ("GENDER = 1", demog["GENDER"].to_numpy() == 1),
            ("Sem hipertensão", demog["HTN"].to_numpy() == 0), ("Com hipertensão", demog["HTN"].to_numpy() == 1),
            ("Não imunossuprimido", demog["IMMUNOCOMPROMISED"].to_numpy() == 0), ("Imunossuprimido", demog["IMMUNOCOMPROMISED"].to_numpy() == 1)]
subgrupos = [r for r in (avaliar_subgrupo(m_, r_) for r_, m_ in recortes) if r]
display(pd.DataFrame(subgrupos).set_index("grupo"))

horizonte = []
for janela in JANELAS[:4]:
    Xh, yh = montar_atributos(janela, "passado")
    aucs, ph = validar(modelo_principal, Xh, yh, repeticoes=3)
    ic = bootstrap_ic(yh.to_numpy(), ph, roc_auc_score, n=600)
    horizonte.append({"janela": ROTULO_JANELA[janela], "n": int(len(yh)), "prev": float(yh.mean()),
                      "auc": float(aucs.mean()), "ic": [float(ic[0]), float(ic[1])]})
display(pd.DataFrame(horizonte).set_index("janela"))

dados_rob = {"subgrupos": subgrupos, "horizonte": horizonte, "modelo": PRINCIPAL}

corpo = r"""
<div class="grid gap-3 lg:grid-cols-12">
  <section class="card p-6 lg:col-span-7" data-revelar>
    <p class="eyebrow flex items-center gap-2"><i data-lucide="users-round" class="size-3.5"></i> AUROC por subgrupo · IC 95 %</p>
    <svg id="floresta" class="mt-4 w-full overflow-visible" viewBox="0 0 470 330" role="img" aria-label="Gráfico de floresta por subgrupo"></svg>
    <p class="mt-1 text-[11px] text-bone-500">Quadrado ∝ n · cor da etiqueta: calibração no agregado (risco previsto − observado)</p>
  </section>
  <section class="card p-6 lg:col-span-5" data-revelar>
    <p class="eyebrow flex items-center gap-2"><i data-lucide="hourglass" class="size-3.5"></i> Horizonte: prever a partir de cada janela</p>
    <svg id="horiz" class="mt-4 w-full overflow-visible" viewBox="0 0 340 300" role="img" aria-label="AUROC por janela de previsão"></svg>
    <p class="mt-1 text-[11px] leading-relaxed text-bone-500">Linha: AUROC (faixa = IC 95 %). Barras: pacientes ainda fora da UTI e a fração que irá para a UTI.</p>
  </section>
</div>
"""

script = r"""
// Gráfico de floresta
const S = D.subgrupos, svg = $("#floresta"), W = 470, m = { l: 140, r: 70, t: 10 }, lin = 34, H = m.t + S.length * lin + 24;
svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
const x = escala(0.4, 1, m.l, W - m.r), nmax = Math.max(...S.map((s) => s.n));
[0.5, 0.6, 0.7, 0.8, 0.9, 1].forEach((v) => { svgEl("line", { x1: x(v), x2: x(v), y1: m.t, y2: H - 22, stroke: v === 0.5 ? "rgba(255,255,255,.22)" : "rgba(255,255,255,.05)", "stroke-dasharray": v === 0.5 ? "4 4" : "" }, svg);
  svgEl("text", { x: x(v), y: H - 6, "text-anchor": "middle", class: "fill-bone-500 font-mono text-[9px]" }, svg).textContent = fmt(v, 1); });
svgEl("line", { x1: x(S[0].auc), x2: x(S[0].auc), y1: m.t, y2: H - 22, stroke: "#8ef0c8", opacity: 0.4 }, svg);
S.forEach((s, i) => {
  const yy = m.t + i * lin + lin / 2, g = svgEl("g", { class: "cursor-default" }, svg);
  svgEl("text", { x: m.l - 12, y: yy + 4, "text-anchor": "end", class: `${i ? "fill-bone-200" : "fill-bone-50 font-semibold"} text-[11px]` }, g).textContent = s.grupo;
  const ic = svgEl("line", { x1: x(s.ic[0]), x2: x(s.ic[0]), y1: yy, y2: yy, stroke: "#cfccc2", "stroke-width": 1.5 }, g);
  gsap.to(ic, { attr: { x2: x(Math.min(1, s.ic[1])) }, duration: 0.8, delay: 0.2 + i * 0.06, ease: "expo.out" });
  const lado = 6 + 8 * Math.sqrt(s.n / nmax);
  const q = svgEl("rect", { x: x(s.auc) - lado / 2, y: yy - lado / 2, width: lado, height: lado, rx: 2, fill: i ? "#e4e1d8" : "#8ef0c8" }, g);
  gsap.from(q, { opacity: 0, scale: 0, transformOrigin: "center", duration: 0.5, delay: 0.4 + i * 0.06, ease: "back.out(2)" });
  const cal = s.cal, cor = Math.abs(cal) < 0.03 ? "#8ef0c8" : cal > 0 ? COR.uti : COR.alta;
  const t = svgEl("text", { x: W - m.r + 10, y: yy + 4, class: "font-mono text-[10px]", fill: cor }, g); t.textContent = (cal >= 0 ? "+" : "") + fmt(cal * 100, 1) + " pp";
  g.addEventListener("pointermove", (e) => dica(`<b>${s.grupo}</b> · n = ${s.n} · ${pct(s.prev, 0)} UTI<br>AUROC <b>${fmt(s.auc, 3)}</b> [${fmt(s.ic[0], 3)}; ${fmt(s.ic[1], 3)}]<br>
    risco previsto − observado: <b>${(cal >= 0 ? "+" : "") + fmt(cal * 100, 1)} pp</b> ${Math.abs(cal) < 0.03 ? "(bem calibrado)" : cal > 0 ? "(superestima)" : "(subestima)"}`, e.clientX, e.clientY));
  g.addEventListener("pointerleave", () => dica(null));
});

// Horizonte
const Hz = D.horizonte, hs = $("#horiz"), W2 = 340, H2 = 300, m2 = { l: 40, r: 14, t: 14, b: 40 };
const xh = (i) => m2.l + (i + 0.5) * ((W2 - m2.l - m2.r) / Hz.length);
const ya = escala(0.5, 0.9, H2 - m2.b, m2.t), nmx = Math.max(...Hz.map((h) => h.n)), yb = escala(0, nmx * 2.4, H2 - m2.b, m2.t);
[0.5, 0.6, 0.7, 0.8, 0.9].forEach((v) => { svgEl("line", { x1: m2.l, x2: W2 - m2.r, y1: ya(v), y2: ya(v), stroke: "rgba(255,255,255,.05)" }, hs);
  svgEl("text", { x: m2.l - 8, y: ya(v) + 3, "text-anchor": "end", class: "fill-bone-500 font-mono text-[9px]" }, hs).textContent = fmt(v, 1); });
Hz.forEach((h, i) => {
  const total = svgEl("rect", { x: xh(i) - 16, width: 32, y: H2 - m2.b, height: 0, rx: 4, fill: COR.alta, opacity: 0.28 }, hs);
  const uti = svgEl("rect", { x: xh(i) - 16, width: 32, y: H2 - m2.b, height: 0, rx: 4, fill: COR.uti, opacity: 0.5 }, hs);
  gsap.to(total, { attr: { y: yb(h.n), height: H2 - m2.b - yb(h.n) }, duration: 0.9, delay: i * 0.1, ease: "expo.out" });
  gsap.to(uti, { attr: { y: yb(h.n * h.prev), height: H2 - m2.b - yb(h.n * h.prev) }, duration: 0.9, delay: 0.15 + i * 0.1, ease: "expo.out" });
  svgEl("text", { x: xh(i), y: H2 - m2.b + 16, "text-anchor": "middle", class: "fill-bone-300 text-[10px]" }, hs).textContent = h.janela;
  svgEl("text", { x: xh(i), y: H2 - m2.b + 30, "text-anchor": "middle", class: "fill-bone-500 font-mono text-[9px]" }, hs).textContent = `n=${h.n} · ${pct(h.prev, 0)}`;
});
const faixa = svgEl("path", { d: Hz.map((h, i) => `${i ? "L" : "M"}${xh(i)},${ya(h.ic[1])}`).join("") + Hz.slice().reverse().map((h, k) => `L${xh(Hz.length - 1 - k)},${ya(h.ic[0])}`).join("") + "Z",
  fill: "#8ef0c8", opacity: 0.1 }, hs);
gsap.from(faixa, { opacity: 0, duration: 1, delay: 0.5 });
desenhar(svgEl("path", { d: Hz.map((h, i) => `${i ? "L" : "M"}${xh(i)},${ya(h.auc)}`).join(""), fill: "none", stroke: "#8ef0c8", "stroke-width": 2 }, hs), 1, 0.3);
Hz.forEach((h, i) => { const c = svgEl("circle", { cx: xh(i), cy: ya(h.auc), r: 4.5, fill: "#07090b", stroke: "#8ef0c8", "stroke-width": 2 }, hs);
  const alvo = svgEl("rect", { x: xh(i) - 30, y: m2.t, width: 60, height: H2 - m2.t - m2.b, fill: "transparent" }, hs);
  alvo.addEventListener("pointermove", (e) => { Motion.animate(c, { r: 7 }, { duration: 0.15 });
    dica(`<b>prevendo a partir de ${h.janela}</b><br>AUROC <b>${fmt(h.auc, 3)}</b> [${fmt(h.ic[0], 3)}; ${fmt(h.ic[1], 3)}]<br>${h.n} pacientes fora da UTI · ${pct(h.prev)} irão para a UTI`, e.clientX, e.clientY); });
  alvo.addEventListener("pointerleave", () => { Motion.animate(c, { r: 4.5 }, { duration: 0.2 }); dica(null); }); });
icones(); revelar();
"""
widget("10_robustez", corpo, script, dados_rob, altura=520, titulo="Robustez: subgrupos e horizonte")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 15. Explorador de pacientes

**O que faz:** junta tudo num painel por paciente da coorte `0–2 h`:

- **risco** do ensemble (média e intervalo de 5 % a 95 %) num medidor animado;
- **conjunto conformal** com α = 10 %;
- **linha do tempo** das 5 janelas, com o momento de entrada na UTI;
- **sinais vitais observados** janela a janela, com lacunas onde não houve medida (nada é imputado);
- **contribuições** dos atributos: coeficiente × valor padronizado na regressão logística. É a única
  decomposição exata e aditiva entre os três modelos, e está na escala de log-odds.

A lista à esquerda rola com Lenis, tem busca por número e ordenação por risco ou incerteza.

**Por que:** métricas agregadas escondem casos. Abrir pacientes um a um é como se encontram padrões de
erro: graves sem nenhum exame, pacientes estáveis com um único valor extremo, e onde o conjunto
conformal fica ambíguo.

**Ressalva:** as contribuições vêm de uma logística ajustada em **toda** a coorte. Elas explicam o
modelo linear e não são a probabilidade fora-da-dobra mostrada no medidor.

**Resultado esperado:** um painel navegável. Comece pelos pacientes de maior incerteza.
""")
code(r'''
logit = clone(MODELOS["Regressão logística"]).fit(X0, y0)
imp_, esc_, lr_ = logit.named_steps["simpleimputer"], logit.named_steps["standardscaler"], logit.named_steps["logisticregression"]
Zx = esc_.transform(imp_.transform(X0))
contrib = Zx * lr_.coef_[0]                                          # log-odds por atributo
colunas_x = list(X0.columns)
vitais_obs = bruto.set_index(ID)
pacientes_exp = []
conj10 = codigo_conj[0.1]
for i, pid in enumerate(X0.index):
    top = np.argsort(-np.abs(contrib[i]))[:6]
    linhas_p = vitais_obs.loc[pid].sort_values("JANELA_IDX")
    pacientes_exp.append({
        "id": int(pid), "y": int(y_arr[i]), "idade": str(linhas_p["AGE_PERCENTIL"].iloc[0]), "genero": int(linhas_p["GENDER"].iloc[0]),
        "risco": float(risco_med[i]), "p5": float(risco_p5[i]), "p95": float(risco_p95[i]), "dp": float(risco_dp[i]),
        "conj": int(conj10[i]), "uti": linhas_p[ALVO].astype(int).tolist(), "na": int(n_ausentes[i]),
        "vitais": [[None if pd.isna(v) else round(float(v), 3) for v in linhas_p[f"{a}_MEAN"]] for a in VITAIS],
        "contrib": [[rotulo_attr(colunas_x[k]), round(float(contrib[i, k]), 3)] for k in top],
    })
dados_exp = {"pacientes": pacientes_exp, "janelas": [ROTULO_JANELA[j] for j in JANELAS], "vitais": list(NOMES_VITAIS.values()),
             "intercepto": float(lr_.intercept_[0]), "modelo": PRINCIPAL}
print(f"{len(pacientes_exp)} pacientes no explorador · maior incerteza: paciente "
      f"{pacientes_exp[int(np.argmax(risco_dp))]['id']} (dp {risco_dp.max():.3f})")

corpo = r"""
<div class="grid h-[640px] gap-3 lg:grid-cols-12">
  <aside class="card flex min-h-0 flex-col lg:col-span-4" data-revelar>
    <div class="space-y-3 border-b border-line p-4">
      <div class="relative"><i data-lucide="search" class="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-bone-500"></i>
        <input id="busca" type="search" inputmode="numeric" placeholder="Buscar paciente nº" class="w-full rounded-full border border-line bg-white/[0.03] py-2 pr-3 pl-9 text-sm text-bone-100 outline-none placeholder:text-bone-500 focus:border-signal/60"></div>
      <div id="ordem"></div>
    </div>
    <div id="rolagem" class="min-h-0 flex-1 overflow-y-auto overscroll-contain"><ul id="lista" class="divide-y divide-line"></ul></div>
  </aside>
  <section class="card min-h-0 overflow-hidden p-6 lg:col-span-8" data-revelar id="painel"></section>
</div>
"""

script = r"""
const P = D.pacientes;
const CONJ = { 0: ["vazio", "#6f6c65"], 1: ["{sem UTI}", COR.alta], 2: ["{UTI}", COR.uti], 3: ["{UTI, sem UTI} · ambíguo", "#cfccc2"] };
let ordem = "dp", filtro = "", atual = null;
function listar() {
  const lista = P.filter((p) => !filtro || String(p.id).includes(filtro)).sort((a, b) => ordem === "id" ? a.id - b.id : b[ordem] - a[ordem]);
  $("#lista").innerHTML = lista.slice(0, 400).map((p) => `<li><button type="button" data-id="${p.id}" class="flex w-full items-center gap-3 px-4 py-2.5 text-left outline-none transition-colors hover:bg-white/[0.04] focus-visible:bg-white/[0.06] ${p.id === atual ? "bg-white/[0.06]" : ""}">
    <span class="size-2 shrink-0 rounded-full" style="background:${p.y ? COR.uti : COR.alta}"></span>
    <span class="w-12 font-mono text-xs text-bone-300">#${p.id}</span>
    <span class="relative h-1.5 flex-1 rounded-full bg-white/[0.06]"><span class="absolute inset-y-0 rounded-full bg-white/25" style="left:${p.p5 * 100}%;width:${(p.p95 - p.p5) * 100}%"></span>
      <span class="absolute top-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-bone-50" style="left:${p.risco * 100}%"></span></span>
    <span class="w-10 text-right font-mono text-xs tabular-nums text-bone-100">${pct(p.risco, 0)}</span></button></li>`).join("");
  $$("#lista [data-id]").forEach((b) => b.addEventListener("click", () => mostrar(+b.dataset.id)));
}
segmentado($("#ordem"), [["dp", "Mais incertos"], ["risco", "Maior risco"], ["id", "Nº"]], "dp", (v) => { ordem = v; listar(); });
$("#busca").addEventListener("input", (e) => { filtro = e.target.value.trim(); listar(); });
lenisLocal($("#rolagem"), $("#lista"));

function mostrar(id) {
  atual = id; listar();
  const p = P.find((q) => q.id === id), entrada = p.uti.indexOf(1);
  const desfecho = p.y ? `foi para a UTI em <b>${D.janelas[entrada]}</b>` : "não foi para a UTI";
  $("#painel").innerHTML = `
  <div class="flex flex-wrap items-start justify-between gap-4" data-sub>
    <div><p class="eyebrow">Paciente</p><h2 class="mt-1 font-mono text-3xl text-bone-50">#${p.id}</h2>
      <p class="mt-1 text-sm text-bone-300">idade ${p.idade.replace("th", "º").replace("Above 90º", "acima do 90º")} percentil · GENDER ${p.genero} · ${desfecho}</p></div>
    <span class="rounded-full border px-3 py-1 text-xs" style="border-color:${CONJ[p.conj][1]}66;color:${CONJ[p.conj][1]}">conformal α=0,10: ${CONJ[p.conj][0]}</span>
  </div>
  <div class="mt-5 grid gap-4 md:grid-cols-[200px_1fr]">
    <div class="rounded-3xl border border-line p-4" data-sub>
      <svg viewBox="0 0 200 120" class="w-full"><path d="M20,105 A80,80 0 0 1 180,105" fill="none" stroke="rgba(255,255,255,.08)" stroke-width="14" stroke-linecap="round"/>
        <path id="faixa" fill="none" stroke="rgba(255,255,255,.22)" stroke-width="14" stroke-linecap="round"/>
        <path id="arco" d="M20,105 A80,80 0 0 1 180,105" fill="none" stroke="${p.risco > 0.5 ? COR.uti : COR.alta}" stroke-width="6" stroke-linecap="round"/>
        <text x="100" y="92" text-anchor="middle" class="fill-bone-50 font-mono text-[26px]" id="rv">0%</text>
        <text x="100" y="112" text-anchor="middle" class="fill-bone-500 font-mono text-[9px]">5–95 %: ${pct(p.p5, 0)}–${pct(p.p95, 0)}</text></svg>
      <p class="mt-1 text-center text-[11px] text-bone-400">risco de UTI · ensemble de 40</p>
      <p class="mt-2 text-center font-mono text-[10px] text-bone-500">${p.na} de 8 famílias sem dado</p>
    </div>
    <div class="rounded-3xl border border-line p-4" data-sub>
      <p class="eyebrow mb-3">Linha do tempo</p>
      <div class="grid grid-cols-5 gap-1.5">${D.janelas.map((j, k) => `<div class="rounded-xl border p-2 text-center ${p.uti[k] ? "border-uti/50 bg-uti/10" : "border-line"}">
        <i data-lucide="${p.uti[k] ? "bed-double" : k === 0 ? "door-open" : "clock-3"}" class="mx-auto size-4 ${p.uti[k] ? "text-uti" : "text-bone-400"}"></i>
        <p class="mt-1 text-[10px] text-bone-300">${j}</p></div>`).join("")}</div>
      <div class="mt-4 grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-3" id="spark"></div>
    </div>
  </div>
  <div class="mt-4 rounded-3xl border border-line p-4" data-sub>
    <p class="eyebrow mb-3">Contribuições na regressão logística (log-odds)</p>
    <div class="space-y-1.5" id="contrib"></div>
  </div>`;
  // Medidor: arco de 0 a risco (GSAP), faixa de incerteza estática
  const arco = $("#arco"), L = arco.getTotalLength();
  const ponto = (t) => { const a = Math.PI * (1 - t); return [100 + 80 * Math.cos(a), 105 - 80 * Math.sin(a)]; };
  const [a1, b1] = ponto(p.p5), [a2, b2] = ponto(p.p95);
  $("#faixa").setAttribute("d", `M${a1},${b1} A80,80 0 0 1 ${a2},${b2}`);
  arco.style.strokeDasharray = L; arco.style.strokeDashoffset = L;
  const o = { v: 0 };
  gsap.to(o, { v: p.risco, duration: REDUZIR ? 0 : 1, ease: "expo.out", onUpdate: () => { arco.style.strokeDashoffset = L * (1 - o.v); $("#rv").textContent = pct(o.v, 0); } });
  // Sparklines dos sinais vitais (lacunas onde não houve medida)
  $("#spark").innerHTML = D.vitais.map((nome, k) => {
    const v = p.vitais[k], W = 120, H = 34, xs = (i) => 4 + i * ((W - 8) / 4), ys = (y) => H - 4 - ((y + 1) / 2) * (H - 8);
    let d = "", aberto = false;
    v.forEach((y, i) => { if (y == null) { aberto = false; return; } d += `${aberto ? "L" : "M"}${xs(i)},${ys(y)}`; aberto = true; });
    const pts = v.map((y, i) => y == null ? `<circle cx="${xs(i)}" cy="${H / 2}" r="1.6" fill="#4e4c47"/>` : `<circle cx="${xs(i)}" cy="${ys(y)}" r="2.4" fill="${p.uti[i] ? COR.uti : "#e4e1d8"}"/>`).join("");
    const ult = [...v].reverse().find((y) => y != null);
    return `<div><div class="flex justify-between text-[10px]"><span class="text-bone-400">${nome}</span><span class="font-mono text-bone-200">${ult == null ? "—" : fmt(ult, 2)}</span></div>
      <svg viewBox="0 0 ${W} ${H}" class="w-full"><line x1="4" x2="${W - 4}" y1="${ys(0)}" y2="${ys(0)}" stroke="rgba(255,255,255,.06)"/><path d="${d}" fill="none" stroke="#b3b0a6" stroke-width="1.5"/>${pts}</svg></div>`;
  }).join("");
  // Contribuições: barras divergentes a partir do zero
  const mx = Math.max(...p.contrib.map((c) => Math.abs(c[1])), 0.1);
  $("#contrib").innerHTML = p.contrib.map(([n, v]) => `<div class="grid grid-cols-[minmax(0,11rem)_1fr_3.5rem] items-center gap-3 text-xs">
    <span class="truncate text-bone-200" title="${n}">${n}</span>
    <div class="relative h-2.5"><div class="absolute inset-y-0 left-1/2 w-px bg-white/15"></div>
      <div class="c absolute inset-y-0 rounded-full" style="${v >= 0 ? "left:50%" : "right:50%"};width:0;background:${v >= 0 ? COR.uti : COR.alta}" data-w="${Math.abs(v) / mx * 50}"></div></div>
    <span class="text-right font-mono tabular-nums ${v >= 0 ? "text-uti" : "text-alta"}">${v >= 0 ? "+" : ""}${fmt(v, 2)}</span></div>`).join("") +
    `<p class="pt-1 text-[10px] text-bone-500">laranja empurra para UTI · azul afasta · intercepto ${fmt(D.intercepto, 2)}</p>`;
  $$("#contrib .c").forEach((b, i) => Motion.animate(b, { width: b.dataset.w + "%" }, { delay: 0.2 + i * 0.05, type: "spring", stiffness: 120, damping: 18 }));
  gsap.from($$("[data-sub]", $("#painel")), { y: 14, opacity: 0, duration: REDUZIR ? 0 : 0.5, stagger: 0.07, ease: "expo.out" });
  icones();
}
listar();
mostrar(P.slice().sort((a, b) => b.dp - a.dp)[0].id);
icones(); revelar();
"""
widget("11_explorador_pacientes", corpo, script, dados_exp, altura=690, titulo="Explorador de pacientes")
''')

# ---------------------------------------------------------------------------------------------
md(r"""
## 16. Limitações e vieses

**Dados**
- **Um hospital, uma onda.** Os dados são de 2020, de um hospital privado de alta complexidade em São
  Paulo. Perfil socioeconômico, protocolos de internação e critérios de UTI não se transferem
  automaticamente para o SUS, outras regiões ou variantes posteriores com vacinação. Qualquer uso exige
  **validação externa**.
- **Normalização opaca.** Os valores vêm reescalados para [−1, 1] pelos autores, sem os parâmetros. Não
  dá para aplicar o modelo a dados novos em unidades clínicas, nem checar plausibilidade fisiológica.
- **Janelas agregadas.** "0–2 h" mistura o que foi medido aos 5 minutos e aos 115 minutos, e não se
  sabe a hora exata da entrada na UTI dentro da janela. Parte do sinal na janela de entrada pode já ser
  pós-admissão.
- **Rótulo como decisão.** `ICU = 1` registra que o paciente foi internado na UTI, o que depende de
  vaga, protocolo e julgamento clínico. O modelo aprende a decisão do hospital, não a "gravidade
  verdadeira".
- **Codificações sem dicionário.** `GENDER` e os `DISEASE GROUPING` não têm legenda pública. As análises
  de subgrupo por sexo não podem ser interpretadas clinicamente.

**Método**
- **n pequeno** (≈ 350 pacientes na coorte de 0–2 h). Os ICs de subgrupo são largos, e diferenças de
  0,02–0,03 em AUROC estão dentro do ruído.
- **Ausência informativa é frágil.** O sinal aqui é fraco (p ≈ 0,07 para sinais vitais), mas o modelo pode
  aprender que "não ter exame" significa algo. Se o hospital mudar a rotina de coleta, esse sinal muda
  junto. É uma das primeiras coisas a monitorar em produção.
- **Estável ≠ informado.** Os pacientes sem exames recebem previsões estáveis (baixa incerteza de ensemble)
  baseadas quase só na idade. Baixa variância entre modelos não garante uma boa previsão.
- **Calibração da logística.** Com 92 atributos para 353 pacientes, até o modelo linear regularizado fica
  superconfiante (inclinação 0,41). Seria preciso mais regularização ou seleção de atributos.
- **Conformal assume trocabilidade.** A cobertura garantida vale para pacientes como os desta coorte.
  Com mudança de população (*dataset shift*), a garantia cai.
- **Importância ≠ causa.** A permutação mede o uso pelo modelo, e as contribuições da logística são
  associações condicionais.
- **Hiperparâmetros fixos**, escolhidos *a priori* e não ajustados nos dados, de propósito, para não
  otimizar no próprio teste. Uma busca aninhada poderia ganhar alguns centésimos.

**O que este notebook mostrou que muitos notebooks públicos deste dataset não mostram:** a receita
`ffill + bfill` vaza informação do futuro e infla a AUROC (§7). A pergunta "quem vai para a UTI"
precisa excluir quem já está lá. E, para os casos difíceis, a resposta honesta é muitas vezes um
conjunto ambíguo, não uma probabilidade com cara de certeza.
""")

md(r"""
## 17. Exportação para o site

**O que faz:** grava `web/public/data/p02/resumo.json` com os números do notebook: coorte, vazamento,
métricas, horizonte, subgrupos e um resumo conformal. A seção do Projeto 2 no site consome esse arquivo,
no mesmo padrão do `manifest.json` do Projeto 1.

**Resultado esperado:** o caminho do arquivo, seu tamanho e a lista dos widgets salvos em
`notebooks/figs/p02/`.
""")
code(r'''
resumo_site = {
    "gerado_em": pd.Timestamp.now(tz="America/Sao_Paulo").isoformat(), "fonte": FONTE, "sintetico": SINTETICO,
    "coorte": resumo_coorte,
    "atributos": {"brutos": len(candidatas), "unicos": len(ATRIBUTOS), "familias": list(FAMILIAS)},
    "ausencia_informativa": {"vital": dados_aus["vital"], "exame": dados_aus["exame"]},
    "vazamento": {"celulas_futuro": vindas_futuro, "celulas_da_uti": da_uti, "celulas_total": celulas_total,
                  "auroc": {m: {c: float(v) for c, v in tabela_vaz.loc[m, ["Receita do Kaggle", "Só o passado"]].items()} for m in MODELOS}},
    "tarefa": {"janela": "0-2", "n": int(len(y0)), "prevalencia": float(y0.mean())},
    "metricas": {m: dados_mod["met"][m] for m in MODELOS}, "principal": PRINCIPAL,
    "importancia_familias": dados_imp["familias"],
    "conformal": [r for r in dados_inc["resumo"] if r["alfa"] in (0.05, 0.1, 0.2)],
    "horizonte": horizonte, "subgrupos": subgrupos,
    "widgets": sorted(p.name for p in DIR_FIGS.glob("*.html")),
}
destino = DIR_EXPORT / "resumo.json"
destino.write_text(_json_seguro(resumo_site).replace("<\\/", "</"), encoding="utf-8")
print(f"{destino.relative_to(RAIZ)} ({destino.stat().st_size / 1024:.1f} KB)")
for p in sorted(DIR_FIGS.glob("*.html")):
    print(f"  widget: {p.relative_to(RAIZ)} ({p.stat().st_size / 1024:.0f} KB)")
''')

# =============================================================================================
nb = nbf.v4.new_notebook()
nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})
nb.cells = [nbf.v4.new_markdown_cell(t) if k == "md" else nbf.v4.new_code_cell(t) for k, t in celulas]
SAIDA.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, SAIDA)
print(f"Notebook gravado em {SAIDA} ({len(celulas)} células)")
