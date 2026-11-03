import numpy as np


def pooled_metric(
    indiv_metrics: np.ndarray, indiv_stds: np.ndarray, indiv_counts: np.ndarray
) -> tuple[float, float]:
    """
    Computes the pooled metric and its standard deviation from individual metrics, standard deviations, and counts.

    Args:
        indiv_metrics (np.ndarray): Array of individual metrics.
        indiv_stds (np.ndarray): Array of individual standard deviations.
        indiv_counts (np.ndarray): Array of counts corresponding to each individual metric.

    Returns:
        tuple[float, float]: The pooled metric and its standard deviation.
    """
    if (indiv_metrics.ndim != 1) or (indiv_counts.ndim != 1):
        raise ValueError("Input arrays must be one-dimensional.")

    if len(indiv_metrics) != len(indiv_counts):
        raise ValueError("Input arrays must have the same length.")

    if indiv_stds.ndim != 1:
        raise ValueError("Input arrays must be one-dimensional.")

    if len(indiv_metrics) != len(indiv_stds):
        raise ValueError("Input arrays must have the same length.")

    total_count = np.sum(indiv_counts)
    overall_metrics = np.sum(indiv_metrics * indiv_counts) / total_count

    # Calculate overall standard deviation
    overall_variance = (
        np.sum((indiv_stds**2 + (indiv_metrics - overall_metrics) ** 2) * indiv_counts)
        / total_count
    )
    overall_stds = np.sqrt(overall_variance)

    return float(overall_metrics), float(overall_stds)
