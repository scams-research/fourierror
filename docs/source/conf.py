from fourierror import __version__

project = "fourierror"
copyright = "2026, fourierror developers"
author = "fourierror developers"

version = __version__
release = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "myst_parser",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_autodoc_typehints",
    "nbsphinx",
]

nbsphinx_timeout = 900
nbsphinx_kernel_name = "python3"
templates_path = ["_templates"]

autodoc_member_order = "bysource"
autodoc_default_options = {
    "special-members": "__add__, __radd__, __sub__, __rsub__, __mul__, __rmul__, "
    "__truediv__, __rtruediv__, __neg__, __abs__, __pow__, __getitem__",
}


def _skip_unsupported(app, what, name, obj, skip, options):
    """Hide the generated stubs that only raise CovarianceError."""
    if getattr(obj, "_covariance_unsupported", False):
        return True
    return None


def setup(app):
    app.connect("autodoc-skip-member", _skip_unsupported)


source_suffix = [".rst", ".md"]
master_doc = "index"
language = "en"
exclude_patterns = []

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_theme_options = {
    "logo": {
        "image_light": "logo_light.png",
        "image_dark": "logo_dark.png",
    },
    "header_links_before_dropdown": 6,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/scams-research/fourierror",
            "icon": "fab fa-github-square fa-xl",
            "type": "fontawesome",
        }
    ],
    "pygments_light_style": "tango",
    "pygments_dark_style": "monokai",
}
html_sidebars = {}
htmlhelp_basename = "fourierrordoc"

latex_documents = [
    (
        master_doc,
        "fourierror.tex",
        "fourierror Documentation",
        "fourierror developers",
        "manual",
    ),
]

man_pages = [(master_doc, "fourierror", "fourierror Documentation", [author], 1)]

texinfo_documents = [
    (
        master_doc,
        "fourierror",
        "fourierror Documentation",
        author,
        "fourierror",
        "One line description of project.",
        "Miscellaneous",
    ),
]

epub_exclude_files = ["search.html"]

intersphinx_mapping = {
    "scipp": ("https://scipp.github.io/", None),
}
