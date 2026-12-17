"""Hypothesis tests for DA set-ups: a few variants, several seeds, a verdict per question.

    base        Variant, Hypothesis, item / raw_diff / diff_text helpers
    study       Study: the adapter a study writes (how to run a variant, where its scores are)
    framework   run / summarise / plot driver, command line, report (report.md, verdict.json, summary_table.csv, figures)
    templates   Pairwise, VsBaseline, Ladder, CentredPriorCalibratedOpenLoop

Minimal use (see examples/04_own_study.py):

    class MyStudy(Study): ...                         # command() / run_variant() and collect()
    class FilterChoice(Pairwise):
        id, slug, title, question = 1, 'filter', 'EnKF vs PF', 'Which filter is better calibrated?'
        metrics = [('crps', 'lower', None, 'CRPS (primary)'), ('coverage', 'closer', 'cov_target', '90 % coverage')]
        def variants(self, o): return [Variant('both', da=['enkf', 'pf'])]
    framework.main(MyStudy(), {1: FilterChoice()}, 'run', 1)
"""
from .base import Hypothesis, Variant, diff_text, item, raw_diff
from .framework import build_parser, do_plot, do_run, do_summarise, main, main_all, make_opts, plot_groups
from .study import Study
from .templates import CentredPriorCalibratedOpenLoop, Ladder, Pairwise, VsBaseline

__all__ = ['Hypothesis', 'Variant', 'diff_text', 'item', 'raw_diff', 'build_parser', 'do_plot', 'do_run', 'do_summarise',
           'main', 'main_all', 'make_opts', 'plot_groups', 'Study', 'CentredPriorCalibratedOpenLoop', 'Ladder', 'Pairwise',
           'VsBaseline']
