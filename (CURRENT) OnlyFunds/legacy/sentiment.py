"""Retired placeholder. Market sentiment now comes from the Control Centre's display-only combined gauge."""


def fetch_sentiment_score(pair):
    """This used to return a random number. It now refuses, so invented sentiment can never be used."""
    raise RuntimeError("legacy sentiment has no real data source; use the Control Centre's market gauge")
