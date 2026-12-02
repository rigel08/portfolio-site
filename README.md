# Portfolio site

A one-page static portfolio for five healthcare-AI projects. Plain HTML, CSS and a little vanilla
JavaScript: no build step, no frameworks, no external fonts or trackers.

```
index.html      the whole page
styles.css      light and dark themes, layout, responsive rules
main.js         theme toggle, fade-in on scroll, active nav link
assets/         headline figures copied from each project's results/, plus the favicon
NUMBERS.md      every number on the page and the results file it comes from
demos/          live in-browser demos (ONNX Runtime Web), one folder per project; see demos/VERIFY.md
```

## View it locally

Opening `index.html` directly in a browser works. For a result closer to GitHub Pages, serve the
folder:

```bash
python3 -m http.server 8000
```

Then open <http://localhost:8000>.

## Before publishing: fill in the placeholders

Search `index.html` for `[` to find them:

- `[University]` and the one or two sentences about you in the About section
- LinkedIn, résumé PDF and contact links (they point to `#` for now)

All five repo links point to public repositories. The sepsis card's "Paper (PDF)" link points to
`paper/worried_doctors.pdf` on the `main` branch of `rigel08/sepsis-early-warning`, so it works
once that file is pushed.

## Deploy to GitHub Pages

Option A, a user site at `https://rigel08.github.io/`:

1. Create a public repository named exactly `rigel08.github.io` on GitHub.
2. Push this folder to it:

   ```bash
   git remote add origin https://github.com/rigel08/rigel08.github.io.git
   ```

   ```bash
   git push -u origin main
   ```

3. On GitHub: Settings → Pages → Build and deployment → Source: "Deploy from a branch", Branch:
   `main`, folder `/ (root)`. The site goes live within a minute or two.

Option B, a project site at `https://rigel08.github.io/portfolio-site/`: same steps with a
repository named `portfolio-site`. All paths in the page are relative, so it works under a
sub-path without changes.

The empty `.nojekyll` file tells GitHub Pages to serve the files as they are.

## Notes

- Respects `prefers-color-scheme` and `prefers-reduced-motion`; the theme toggle remembers the
  visitor's choice in `localStorage`.
- Figures open full size in a new tab.
- None of the projects is a medical device or meant for clinical use; the footer says so.

## Live demos

`demos/` holds a page per project. Four run the trained model in the visitor's browser with ONNX Runtime
Web 1.31.1 (pinned on jsDelivr), so nothing is uploaded; Worried Doctors replays saved model outputs and
says so. Models are compressed to fit GitHub Pages (fp16 or int8 weights, fp32 compute). How the browser
outputs were checked against Python: [demos/VERIFY.md](demos/VERIFY.md).
