# bloodtorch branding kit

![Open weights, held to the light.](social/card.png)

A tensor and neural-network inference library in Blood, with an API that follows PyTorch. This folder holds its visual identity: guidelines (this file), [instructions for coding agents](AGENTS.md), [prompts](PROMPTS.md) and the assets.

## The idea: light on the past

A torch is also a flashlight. Press one against your hand and the blood glows. Here the light is attention, and the specification requires that attention never reaches a future token. That rule has a shape, the causal mask, and the mask looks like a beam.

## The family

bloodtorch is one of five sibling projects: sanguine, bloodline, bloodtorch, hemoterm and hematome. The Blood language owns the red drop, so the siblings are the laboratory: each shows something you learn from blood once it has been drawn. They share five rules.

1. **No drops.** No drips, splatter, fangs, hearts, needles or gore either. The drop means the language. It appears only as the official Blood logo, unmodified, in a "written in Blood" credit.
2. **Red is what is live.** One red thing per composition. Never use red for decoration, backgrounds or body text.
3. **Structure wears the tube colour.** Laboratories colour-code tube caps by what is inside. Each project has one, and it colours everything that is neither red nor neutral.
4. **The picture must be true.** Every shape comes from the real mechanism. If a drawing would suit a sibling just as well, reject it.
5. **Say the limits at the same volume.** No "unbreakable", no "provably safe".

## Logo

A 5 x 5 lower-triangular grid. The diagonal is brightest and older tokens dim towards the lower left. Masked positions are tiny dots. The last diagonal cell, the token being generated, is red.

| File | Use |
|---|---|
| [mark-dark.svg](logo/mark-dark.svg), [mark-light.svg](logo/mark-light.svg) | The mark on ink and on paper |
| [mark-mono.svg](logo/mark-mono.svg) | One colour, taken from `currentColor` |
| [lockup-dark.svg](logo/lockup-dark.svg), [lockup-light.svg](logo/lockup-light.svg), [lockup-mono.svg](logo/lockup-mono.svg) | Mark and name; the name is stored as paths |

- `dark` files go on dark backgrounds and `light` files on light ones.
- Keep clear space of a quarter of the mark's height on every side.
- Use the full mark from 24 px up. Below that, use the [favicon](icons/favicon.svg): a 3 x 3 version of the same staircase, without the dots.
- Do not recolour, rotate, outline, add effects, or change the number of elements.
- The name is always lowercase, also at the start of a sentence.

## Colour

| Role | On ink | On paper | Contrast on ink / paper |
|---|---|---|---|
| Ground | `#090909` (ink) | `#F3EEE6` (paper) | |
| Text | `#F3EEE6` | `#090909` | 17.2 / 17.2 |
| Structure: serum gold | `#F2B632` | `#8A6100` | 10.9 / 4.8 |
| Live red | `#EC2239` | `#C20F25` | 4.6 / 5.4 |

The gold laboratory tube holds a gel that separates blood into layers. The default ground is **ink**. Every text pair passes WCAG AA (4.5). Colour is never the only signal: the live element also differs in position, shape or fill.

[tokens.css](tokens.css) and [tokens.json](tokens.json) hold these values.

## Type

- **Archivo** for the name and headlines: weight 700, width 112%, tracking -2%.
- **JetBrains Mono** for labels, captions, code and numbers.

Both are in `fonts/` (Latin subset) under the SIL Open Font License; keep the licence files next to them.

## Art direction

Transillumination: warm light passing through layers, dark surroundings, hard-edged cells. Real attention maps from the reference model make the best images, so generate them instead of inventing them.

**Avoid:** flames, matches, the PyTorch logo, wordmark style or orange, brains, neural-network spaghetti. Say "follows PyTorch's names", never anything that suggests PyTorch endorses the project. Also avoid the red cross, red crescent and red crystal, which are protected emblems, and glossy 3D red cells.

[hero.png](art/hero.png) is the main drawing without text, at 2560 x 1280, with [its SVG source](art/hero.svg). [card.png](social/card.png) is the 1280 x 640 social card.

## Voice

Short declarative sentences. Name the mechanism, then the limit. At most one blood pun per page, never explained.

> Open weights, held to the light.

- Same names. Declared effects.
- Every future token stays dark.

**Limit to state:** bloodtorch is pre-alpha and targets CPU inference on one machine. Do not suggest training at scale, GPU support or speed that a published benchmark does not show.

These lines describe what version 0.1 is meant to do. Before publishing one, check it against the current state of the project.

## Motion and sound

- **Motion:** the red cell steps down the diagonal, one cell per token. One movement, under 600 ms, only the red element, off under `prefers-reduced-motion`. See [mark-dark.svg](motion/mark-dark.svg) and [mark-light.svg](motion/mark-light.svg).
- **Sound:** five rising notes, one per token. [cue.wav](sound/cue.wav) is mono, 48 kHz and under a second. Play it only after a click.

## Specimen label

The shared signature for site footers and release images: a thin ruled box in JetBrains Mono, like the label on a tube. Every field is a real value from the build.

```
SPECIMEN   bloodtorch <version>
DRAWN      <commit>   <date>
TOOLCHAIN  blood <version>
STATUS     <status from the README>
```
