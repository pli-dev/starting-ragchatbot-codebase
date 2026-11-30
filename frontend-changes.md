# Frontend Changes: Theme Toggle Button

- **index.html**: Added a fixed top-right `#themeToggle` button with inline SVG sun and moon icons. It has `aria-label` and `aria-pressed`, and the icons are `aria-hidden`. A small inline script applies the saved theme before first paint to avoid a flash. Cache-bust versions bumped to `v=13`.
- **style.css**: Added a `:root[data-theme="light"]` variable set, with dark remaining the default. Added `.theme-toggle` styles: a circular button that matches the surface/border look, with a hover state and a `:focus-visible` ring. The sun and moon icons cross-fade and rotate, and background/text/border colors transition over 0.3s. `prefers-reduced-motion` disables the transitions.
- **script.js**: Added `setupThemeToggle()`. It toggles `data-theme` on `<html>`, saves the choice to `localStorage`, and updates `aria-label` and `aria-pressed`. Keyboard use (Tab, then Enter or Space) works because the control is a native `<button>`.

# Frontend Changes: Light Theme Refinement

- **style.css**: Reworked the `:root[data-theme="light"]` palette with WCAG AA contrast in mind.
  - Backgrounds and surfaces: `#f8fafc` background, `#ffffff` surface, `#f1f5f9` hover.
  - Text: `#0f172a` primary (about 17:1 on the background) and `#475569` secondary (about 7:1).
  - Accent: a darker blue, `#1d4ed8` (hover `#1e40af`), which is about 6.7:1 against white. User message bubbles use the same blue, with white text.
  - Borders and focus: `#cbd5e1` borders and a stronger focus ring.
- **style.css**: Replaced hardcoded colors with theme variables so both themes work. Code and pre backgrounds use `--code-bg`. Error and success messages use `--error-*` and `--success-*`, with darker red and green text on tinted backgrounds in the light theme.
- **index.html**: Bumped the stylesheet cache version to `v=14`.
