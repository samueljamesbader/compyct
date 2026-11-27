# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'Compyct'
copyright = '2026, Samuel James Bader'
author = 'Samuel James Bader'
release = '0.0.2'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
	'myst_parser',
	'sphinx.ext.autodoc',
	'sphinx.ext.autosummary',
	'sphinx.ext.napoleon',
]

source_suffix = {
	'.rst': 'restructuredtext',
	'.md': 'markdown',
}

templates_path = ['_templates']
exclude_patterns = []

# -- Options for autodoc/autosummary -----------------------------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/autosummary.html

# Automatically generate stub .rst files for everything referenced by an
# `autosummary` directive (see docs/source/api.md).
autosummary_generate = True

autodoc_default_options = {
	'members': True,
	'undoc-members': False,
	'show-inheritance': True,
}
autodoc_member_order = 'bysource'
autodoc_typehints = 'description'

# Docstrings in this project are written in Google style.
napoleon_google_docstring = True
napoleon_numpy_docstring = False



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'furo'
html_static_path = ['_static']
