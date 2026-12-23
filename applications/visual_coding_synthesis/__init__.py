"""VisualCoding trajectory-synthesis application.

A downstream application built on the ``visual_coding`` agent: run visual coding
tasks through the coder-verifier loop and persist full trajectories (coder
conversation, verifier log, generated artifacts), then convert them into
OpenAI-compatible SFT data.
"""
