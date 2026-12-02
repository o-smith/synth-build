"""
plotting.py

This module contains functions to plot bivariate distributions.

Functions:
----------
- plot_joint_distribution(data: pd.DataFrame, x: str, y: str, title: str = 'Data') -> None:
    Plots the joint distribution of two variables using scatter plots, KDE
    contours, and marginal histograms.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_joint_distribution(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: str = "Data",
    colour: str = "b",
    data_type_info: dict = None,
    log_x: bool = False,
    log_y: bool = False,
    no_title: bool = False,
    xlim: tuple = None,
    ylim: tuple = None,
    save_path: str | None = None,
) -> None:
    """
    Function to plot the joint distribution of two variables with scatter,
    KDE contour, and marginal histograms, or appropriate plots for categorical data.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing the data to be plotted.

    x : str
        The name of the column to be plotted on the x-axis.

    y : str
        The name of the column to be plotted on the y-axis.

    title : str, optional
        Title of the plot. Default is 'Data'.

    colour : str, optional
        Color used for the plots. Default is "b" (blue).

    data_type_info : dict, optional
        Dictionary containing metadata about the data types of each column.
        Should have structure: {'column_name': {'type': 'categorical' or 'continuous'}}.
        If provided, this will be used to determine whether a variable is categorical.

    log_x : bool, optional
        If True, apply log scale to the x-axis. Default is False.

    log_y : bool, optional
        If True, apply log scale to the y-axis. Default is False.

    Returns
    -------
    None
        Displays the plot.
    """
    sns.set_theme(style="white", color_codes=True)

    # Create a copy of the data to avoid modifying the original DataFrame
    data_copy = data.copy()

    # Handle log transformations: apply log to data if requested
    if log_x:
        if (data_copy[x] <= 0).any():
            raise ValueError(
                f"Column '{x}' contains non-positive values, cannot apply log scale."
            )
        data_copy[x] = np.log(data_copy[x])

    if log_y:
        if (data_copy[y] <= 0).any():
            raise ValueError(
                f"Column '{y}' contains non-positive values, cannot apply log scale."
            )
        data_copy[y] = np.log(data_copy[y])

    # Determine if x and y are categorical
    if data_type_info and x in data_type_info:
        x_is_cat = data_type_info[x]["type"] in [
            "categorical_unordered",
            "categorical_ordered",
        ]
    else:
        x_is_cat = pd.api.types.is_categorical_dtype(
            data_copy[x]
        ) or pd.api.types.is_object_dtype(data_copy[x])

    if data_type_info and y in data_type_info:
        y_is_cat = data_type_info[y]["type"] in [
            "categorical_unordered",
            "categorical_ordered",
        ]
    else:
        y_is_cat = pd.api.types.is_categorical_dtype(
            data_copy[y]
        ) or pd.api.types.is_object_dtype(data_copy[y])

    # Ensure categorical columns are treated as ordered categories
    for col, is_cat in [(x, x_is_cat), (y, y_is_cat)]:
        if is_cat and not pd.api.types.is_categorical_dtype(data_copy[col]):
            data_copy[col] = pd.Categorical(
                data_copy[col], categories=sorted(data_copy[col].unique()), ordered=True
            )

    # Plot based on data types
    if not x_is_cat and not y_is_cat:
        # Both are numerical
        g = sns.JointGrid(data=data_copy, x=x, y=y, space=0, ratio=5)
        g.plot_joint(sns.scatterplot, color=colour, alpha=0.6)
        g.plot_joint(sns.kdeplot, levels=10, color="k", alpha=0.7)  # Add contour plot
        g.plot_marginals(
            sns.histplot, color=colour, alpha=0.6, bins=25, kde=True, stat="density"
        )

    elif x_is_cat and not y_is_cat:
        # x is categorical, y is numerical (Violin plot on x-axis)
        g = sns.JointGrid(data=data_copy, x=x, y=y, space=0, ratio=5)
        g.plot_joint(sns.violinplot, color=colour, inner="quartile", scale="count")
        g.plot_marginals(
            sns.histplot, color=colour, alpha=0.6, bins=25, kde=True, stat="density"
        )

    elif not x_is_cat and y_is_cat:
        # x is numerical, y is categorical (Violin plot on y-axis)
        g = sns.JointGrid(data=data_copy, x=x, y=y, space=0, ratio=5)
        g.plot_joint(
            sns.violinplot, color=colour, inner="quartile", scale="count", orient="h"
        )
        g.plot_marginals(
            sns.histplot, color=colour, alpha=0.6, bins=25, kde=True, stat="density"
        )

    else:
        # Both are categorical
        sns.set_theme(style="white", color_codes=True)
        g = sns.jointplot(data=data_copy, color=colour, x=x, y=y, kind="hist")

    # Set axis labels and title
    g.ax_joint.set_xlabel(f"Log({x})" if log_x else x)
    g.ax_joint.set_ylabel(f"Log({y})" if log_y else y)
    if not no_title:
        g.ax_joint.set_title(title)

    # Set axis limits
    if not x_is_cat and xlim is not None:
        plt.xlim(xlim)
    if not y_is_cat and ylim is not None:
        plt.ylim(ylim)

    # Save and show the plot
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
