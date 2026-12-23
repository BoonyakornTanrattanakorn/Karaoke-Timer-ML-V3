"""Exceptions shared by the app modules."""

from __future__ import annotations


class Cancelled(BaseException):
    """The user pressed Cancel. A BaseException on purpose: the timing code has ``except Exception`` handlers
    that would otherwise turn a cancel into a 'failed' song."""


class UserError(Exception):
    """An error whose message is fit to show to the user as is. ``kind`` lets the window choose a remedy
    (``gpu`` -> offer the CPU, ``network`` / ``disk`` / ... -> retry)."""

    def __init__(self, message: str, kind: str = "other", detail: str = ""):
        super().__init__(message)
        self.kind = kind
        self.detail = detail
