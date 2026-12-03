"""Thin adapter for post-run visual assessment."""

from services.visual_review import review_visual_results


def visual_review_node(state):
    return review_visual_results(state)
