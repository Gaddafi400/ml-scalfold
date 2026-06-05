# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 01 — Exploration
# Notebooks are for *exploration*. Once something works here, it graduates into
# `src/{{ cookiecutter.module_name }}/` as a real function. This `.py` is the jupytext mirror of the
# `.ipynb`, so git diffs are readable and the logic is reviewable.

# %%
from {{ cookiecutter.module_name }}.data import load_dataset

X, y = load_dataset()
X.head()

# %%
X.describe()

# %% [markdown]
# Target class balance:

# %%
y.value_counts()
