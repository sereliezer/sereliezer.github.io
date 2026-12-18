# Research map

This directory vendors the MIT-licensed [research-map](https://github.com/xuyiqing/research-map) v1.0.0 by Yiqing Xu. See `LICENSE`. The example papers have been replaced with Eliezer de Souza da Silva's selected publications; the CSS and renderer have small adaptations for Congo's light/dark appearance and keyboard theme filtering.

## Update the map

1. Add or edit entries in `papers.yaml` (title, author list, year, venue, paper URL, short summary and abstract). Each paper has a unique key.
2. Assign new keys to exactly one theme in `themes.yaml`. Optional `add` and `cut` entries refine the TF-IDF links.
3. From the repository root, regenerate the script (Python 3 + PyYAML):

   ```sh
   python3 -m pip install pyyaml
   tmpdir=$(mktemp -d)
   python3 tools/research-map/build.py --out "$tmpdir"
   cp "$tmpdir/research-map.js" static/js/research-map.js
   rm -r "$tmpdir"
   ```

4. Commit `papers.yaml`, `themes.yaml` and the regenerated `static/js/research-map.js` together. The standard Hugo workflow publishes the bundled script, with no external service or additional deployment dependency.

The 2024 GFlowNet analysis workshop version is represented as the 2024 working-paper year of the 2025 ICLR article; the prior version remains in the publication archive. The causal discovery preprint is represented by its final 2026 journal publication, with the original 2023 year. The UAI 2026 record was sourced from PMLR. The map is a curated view, not a complete bibliographic database.
