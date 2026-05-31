import logging
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from os.path import basename
from pathlib import Path


########################################################################################################################
########################################              SAVE HELPERS             ##########################################
########################################################################################################################


def resolve_results_path(caller_file: str, filename: str) -> Path:
    """
    Resolves the output path for a chart file relative to the caller's directory.

    Constructs the path: [caller_dir]/results/[filename].
    Creates the results directory automatically if it does not exist.

    Args:
        caller_file (str): Absolute path of the calling script. Pass __file__ from the
                           chart-generating caller so results land next to that script.
                           Example: "/home/user/strategies/TTVM/ttvm_chart.py"
        filename (str): Target filename including extension (e.g. "equity_curve.html").

    Returns:
        Path: Absolute path to the output file.

    Example:
        --> path = resolve_results_path("/home/user/strategies/TTVM/ttvm_chart.py", "kghm.html")
        --> print(path)
        /home/user/strategies/TTVM/results/kghm.html
    """
    results_dir = Path(caller_file).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir / filename


def save_plotly(figure: go.Figure, caller_file: str, filename: str) -> None:
    """
    Saves a Plotly figure as an interactive HTML file in the caller's results/ folder.

    The results/ directory is created automatically if it does not exist.
    Logs success or error via the logging module — never raises exceptions.

    Args:
        figure (go.Figure): The Plotly figure to save.
        caller_file (str): Absolute path of the calling script (__file__).
                           Determines where results/ is created.
        filename (str): Target filename without path (e.g. "equity_curve.html").
                        Must include the .html extension.

    Example:
        --> fig = go.Figure()
        --> save_plotly(fig, __file__, "equity_curve.html")
        INFO: ✅ chart_utils.py --- Saved chart to .../results/equity_curve.html
    """
    output_path = resolve_results_path(caller_file, filename)
    try:
        figure.write_html(str(output_path))
        logging.info(f" ✅ {basename(__file__)} --- Saved chart to {output_path}")
    except Exception as error:
        logging.error(f" ❌ {basename(__file__)} --- Failed to save {filename}: {error}")


def save_matplotlib(figure: plt.Figure, caller_file: str, filename: str) -> None:
    """
    Saves a Matplotlib figure as a PNG file in the caller's results/ folder.

    The results/ directory is created automatically if it does not exist.
    Logs success or error via the logging module — never raises exceptions.

    Args:
        figure (plt.Figure): The Matplotlib figure to save.
        caller_file (str): Absolute path of the calling script (__file__).
                           Determines where results/ is created.
        filename (str): Target filename without path (e.g. "monthly_returns_heatmap.png").
                        Must include the .png extension.

    Example:
        --> fig, ax = plt.subplots()
        --> save_matplotlib(fig, __file__, "monthly_returns_heatmap.png")
        INFO: ✅ chart_utils.py --- Saved chart to .../results/monthly_returns_heatmap.png
    """
    output_path = resolve_results_path(caller_file, filename)
    try:
        figure.savefig(str(output_path), dpi=300, bbox_inches="tight")
        logging.info(f" ✅ {basename(__file__)} --- Saved chart to {output_path}")
    except Exception as error:
        logging.error(f" ❌ {basename(__file__)} --- Failed to save {filename}: {error}")


if __name__ == "__main__":
    pass