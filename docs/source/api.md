---
orphan: true
---

# API reference generation

This page isn't meant to be browsed directly — it exists so that [Sphinx
autosummary](https://www.sphinx-doc.org/en/master/usage/extensions/autosummary.html)
has somewhere to discover the directive below and (re)generate the stub pages
under `docs/source/api/` on every build. The site's "API Reference" link
in `index.md` points straight at the generated `compyct` page
(`api/compyct`), not at this page.

```{eval-rst}
.. autosummary::
   :toctree: api
   :recursive:

   compyct
```

