"""Shared data model. All times are integer milliseconds from the start of the media."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Syllable:
    """One karaoke syllable = one `{\\kNN}` span in the source .ass."""

    text: str  # raw text as written (romaji, kana, English, may contain spaces/punctuation)
    start_ms: int
    end_ms: int  # = start of the next syllable in the line, NOT a measured vocal offset
    tag: str = "k"  # k | kf | ko | K  (normalised; junk variants map to "k")
    is_gap: bool = False  # empty/whitespace-only text: a timed pause, not sung


@dataclass
class Line:
    line_id: int  # index of the karaoke line within the song, in source order
    start_ms: int
    end_ms: int
    style: str
    actor: str
    syllables: list[Syllable] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.syllables)


@dataclass
class MoraGroup:
    """Phonetic mora for one non-gap syllable. Boundaries are known only at group edges."""

    syllable_index: int  # index into Line.syllables
    mora: list[str]  # phonetic mora tokens, e.g. ["ro", "u"], ["N"], ["Q", "ko"]; [] if english
    english: str | None = None  # set (e.g. "ROCK") when the syllable is an English span
    ok: bool = True  # False if conversion was ambiguous/failed (counts against quality)
    text: str = ""  # raw syllable text as written
    kind: str = ""  # romaji | kana | english | english_inferred | empty | kanji | fail
    # e.g. "lead_cont" (KM split one mora across syllables: merge with the previous group
    # for scoring), "ruby", "paren", "elision", "split_sokuon"
    flags: list[str] = field(default_factory=list)


@dataclass
class KaraMeta:
    kid: str
    songname: str
    media_filename: str
    media_filesize: int
    duration_s: float
    lyrics_filename: str | None
    langs: list[str]
    series: list[str]
    singers: list[str]
    authors: list[str]  # timer(s) of the karaoke
    songtypes: list[str]
    versions: list[str]  # version tag ids (TV size, full, ...)
    parents: list[str]  # kids of parent karas (KM's own link between versions of a song)
    year: int | None = None
    modified_at: str | None = None
