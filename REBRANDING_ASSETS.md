# Mapeamento de Assets Visuais — KiroCrew → Bambu-Code

Este documento lista todos os assets de imagem e identidade visual que precisam ser
substituídos para o rebranding do produto.

---

## 1. Logo / Mascote principal

### `website/src/assets/kiro-ghost-mark.svg`
- **Uso:** Logo marca principal. Aparece na nav lateral, favicon inline, e como identidade
  central do produto.
- **Dimensões:** `viewBox="210 80 805 1030"` — proporção ~0.78:1 (portrait)
- **Descrição:** Fantasma branco com contorno preto, dois olhos ovais preenchidos. Stroke
  arredondado. Rabo ondulado na base.
- **Substituir por:** Logo principal do Bambu-Code (mascote ou símbolo).

---

## 2. Poses do fantasma (onboarding e UI)

Oito variações de pose usadas no fluxo de onboarding e em telas de estado vazio.

### `website/src/assets/ghost-poses/pose-1.svg`
- **viewBox:** `-14.53 -14.53 281.592 269.26`
- **Descrição:** Fantasma branco com olhos redondos, contorno preto, corpo redondo com
  cauda. Pequeno "fantasminha" separado no canto inferior esquerdo.

### `website/src/assets/ghost-poses/pose-2.svg`
- **viewBox:** `-13.755 -13.755 235.006 265.619`
- **Descrição:** Pose variante — corpo mais compacto.

### `website/src/assets/ghost-poses/pose-3.svg`
- **viewBox:** `-14.245 -14.245 274.679 275.735`
- **Descrição:** Pose variante — corpo ligeiramente maior.

### `website/src/assets/ghost-poses/pose-4.svg`
### `website/src/assets/ghost-poses/pose-5.svg`
### `website/src/assets/ghost-poses/pose-6.svg`
### `website/src/assets/ghost-poses/pose-7.svg`
### `website/src/assets/ghost-poses/pose-8.svg`
- **Descrição:** Demais variações de pose (expressões, inclinações diferentes).
- **Substituir por:** 8 poses do novo mascote Bambu-Code (pode ser reduzido para menos
  poses se o novo conceito não precisar de todas).

---

## 3. Variantes do mascote (onboarding)

### `website/src/assets/onboarding/kiro-ghost-var1.svg`
- **Dimensões:** `width="51" height="48"` — pequeno, usado inline em cards
- **Descrição:** Versão miniatura do fantasma (corpo redondo, olhos, cauda). Estilo limpo.

### `website/src/assets/onboarding/kiro-ghost-var2.svg`
- **Dimensões:** `width="67" height="54"`
- **Descrição:** Versão miniatura ligeiramente maior, sem braços.

### `website/src/assets/onboarding/kiro-ghost-with-arm.svg`
- **Dimensões:** `width="67" height="54"`
- **Descrição:** Fantasma com braço estendido (gestualizando). Usado em steps do
  onboarding que pedem ação do usuário.

### `website/src/assets/onboarding/kiro-ghost-with-arm-outline.svg`
- **Dimensões:** `width="67" height="54"`
- **Descrição:** Versão outline (sem preenchimento) do fantasma com braço. Usado em
  variantes de tema claro.

---

## 4. Mascote animado — Crew Companion app

### `website/src/apps/crew-companion/assets/kiro_idle.svg`
- **Dimensões:** `width="200" height="232"` — `viewBox="-70 -70 560.977 652.0"`
- **Descrição:** Fantasma grande, versão "idle" do pet animado. Base para as animações
  do app Crew Companion (mascote interativo que acompanha o agente).
- **Nota:** Este é o asset mais elaborado — é a base para múltiplas animações CSS/JS.

### Props do Crew Companion (acessórios do mascote)
Estes SVGs são sobrepostos ao mascote como acessórios opcionais:

| Arquivo | Descrição |
|---|---|
| `website/src/apps/crew-companion/assets/props/antenna.svg` | Antena na cabeça |
| `website/src/apps/crew-companion/assets/props/coffee.svg` | Xícara de café |
| `website/src/apps/crew-companion/assets/props/flower.svg` | Flor |
| `website/src/apps/crew-companion/assets/props/partyhat.svg` | Chapéu de festa |
| `website/src/apps/crew-companion/assets/props/popper.svg` | Estouro de confetes |
| `website/src/apps/crew-companion/assets/props/sleepmask.svg` | Máscara de dormir |
| `website/src/apps/crew-companion/assets/props/sunglasses.svg` | Óculos de sol |

---

## 5. Sprite sheet — Issue Radar

### `website/src/apps/issue-radar/components/crew-ghost-sprite.png`
- **Formato:** PNG (sprite sheet pixel art)
- **Descrição:** Sprite sheet do fantasma em estilo pixel art, usado no app Issue Radar
  para mostrar o agente como personagem em cenas animadas. Gerado pelo script
  `crew-ghost-sprite.gen.mjs`.
- **Nota:** Precisa de nova arte pixel-art ou substituição por outro conceito visual.

---

## 6. Ícones do app desktop (Electron)

Todos devem ser substituídos pelo ícone do Bambu-Code nos tamanhos listados.

| Arquivo | Formato | Uso |
|---|---|---|
| `website/electron/icon.ico` | ICO multi-resolução | Janela Windows (canal Stable/Insider) |
| `website/electron/icon.png` | PNG | Taskbar / dock |
| `website/electron/icon-nightly.ico` | ICO | Canal Nightly (ícone diferente por convenção) |
| `website/electron/icon-nightly.png` | PNG | Taskbar Nightly |
| `website/electron/trayTemplate.png` | PNG | Ícone na bandeja do sistema macOS (monocromático) |
| `website/electron/trayTemplate@2x.png` | PNG | Bandeja macOS retina |
| `website/electron/build/icons/16x16.png` | PNG 16×16 | electron-builder |
| `website/electron/build/icons/32x32.png` | PNG 32×32 | electron-builder |
| `website/electron/build/icons/48x48.png` | PNG 48×48 | electron-builder |
| `website/electron/build/icons/64x64.png` | PNG 64×64 | electron-builder |
| `website/electron/build/icons/128x128.png` | PNG 128×128 | electron-builder |
| `website/electron/build/icons/256x256.png` | PNG 256×256 | electron-builder |
| `website/electron/build/icons/512x512.png` | PNG 512×512 | electron-builder |

**Nota sobre trayTemplate:** O macOS usa modo template (monocromático). O arquivo deve
ser preto sobre transparente — o sistema aplica a cor automaticamente para dark/light mode.

---

## 7. Ícones PWA (browser)

| Arquivo | Dimensões | Uso |
|---|---|---|
| `website/public/icon-192.png` | 192×192 | PWA manifest, aba do browser |
| `website/public/icon-512.png` | 512×512 | PWA manifest, splash screen |

---

## 8. Logo do gateway (backend)

Servidos pelo próprio gateway Python para notificações e tray do sistema.

| Arquivo | Uso |
|---|---|
| `src/kiro_crew/static/kirocrew-logo.png` | Logo em notificações do sistema, tray icon fallback |
| `src/kiro_crew/static/kirocrew-logo-nightly.png` | Versão nightly |

---

## 9. Logo no site de documentação

| Arquivo | Uso |
|---|---|
| `site/public/kirocrew-logo.svg` | Logo SVG no site de docs (Vite/Docusaurus) |
| `site/public/kirocrew-logo.png` | Fallback PNG no site de docs |

---

## 10. Banner do README

| Arquivo | Dimensões | Uso |
|---|---|---|
| `assets/banner.svg` | SVG responsivo | Banner no topo do README.md do repositório |

---

## Resumo para produção de assets

### Assets críticos (aparecem imediatamente ao abrir o app)
1. `kiro-ghost-mark.svg` — logo nav
2. `electron/icon.ico` + `icon.png` — ícone da janela
3. `public/icon-192.png` + `icon-512.png` — aba do browser

### Assets de experiência (aparecem durante uso)
4. `ghost-poses/pose-1..8.svg` — 8 poses do onboarding
5. `onboarding/kiro-ghost-var1.svg` + `var2.svg` — variantes inline
6. `onboarding/kiro-ghost-with-arm.svg` + `with-arm-outline.svg` — steps de ação
7. `apps/crew-companion/assets/kiro_idle.svg` — mascote animado principal

### Assets secundários (features específicas)
8. Props do Crew Companion (7 SVGs de acessórios)
9. `crew-ghost-sprite.png` — sprite pixel-art do Issue Radar
10. `src/kiro_crew/static/kirocrew-logo.png` — notificações backend

### Assets de documentação/marketing
11. `assets/banner.svg` — README
12. `site/public/kirocrew-logo.*` — site de docs

---

## Próximos passos após criar os assets

Depois de produzir todos os arquivos acima, os seguintes arquivos de código precisarão
ser atualizados para completar o rebranding:

- `website/index.html` — `<title>` da página
- `website/package.json` — campo `productName`
- `website/src/i18n/locales/en.json` (e outros idiomas) — strings com "Kiro Crew"
- `website/src/components/KiroGhostMark.tsx` — componente React do logo
- `website/src/components/GhostPoses.tsx` — componente das poses
- `website/src/lib/kiroGhostAvatar.ts` — lógica do avatar
- Configuração do gateway: `dashboard.bot_name` em `config.json`
