import marimo

__generated_with = "0.15.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    return (os,)


@app.cell
def _(os):
    os.getcwd()
    return


@app.cell
def _():
    from src import sf
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
