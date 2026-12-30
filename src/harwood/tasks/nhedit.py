"""images.imutil.nhedit: a header edited with its comments, cards put where they belong, and
many edits from one file."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pydantic import Field

from ..core import advice
from ..core.registry import register
from ..core.task import Step, Task, TaskParams, TaskResult
from .imutil import (
    _STANDARD,
    _ask,
    _Edit,
    _expand,
    _find,
    _literal,
    _put,
    _quoted,
    _row,
)

WHY = {
    "read": "The header alone is edited: the pixels are not touched.",
    "edit": "A . leaves a thing as it is: the value, the comment, or both, and then the "
            "field is only printed. A value in parentheses is an expression over the "
            "header, worked out for each image.",
    "commands": "One edit a line, each with its own switches, done in order on every image. "
                "The same file run on another night makes the same edits.",
    "write": "In place, once for each image, after all the edits. HISTORY says what was "
             "there before.",
}

#: Fields that are not keywords: what add writes for them.
TEXTS = {"history": "HISTORY", "comment": "COMMENT", "add_blank": "", "add_textf": "HISTORY"}
#: The room a card has for text after its keyword and a blank, as IRAF fills it.
ROOM = 71
SWITCHES = ("add", "addonly", "delete", "rename", "verify", "show", "update")
OPTIONS = ("field", "value", "comment", "after", "before", *SWITCHES)


@dataclass
class Command:
    """One edit: what nhedit's parameters say, or a line of the command file."""

    fields: str
    value: str = "."
    comment: str = "."
    operation: str = "edit"
    after: str = ""
    before: str = ""
    update: bool = True
    verify: bool = False
    show: bool = True

    @property
    def printing(self) -> bool:
        return self.operation in ("edit", "rename") and self.value == "." \
            and (self.comment == "." or self.operation == "rename")

    @property
    def label(self) -> str:
        what = "print" if self.printing else self.operation
        value = "" if self.printing or self.operation == "delete" else f" = {self.value}"
        return f"{what} {self.fields}{value}"


_WORD = re.compile(r"""[\s,]*(?:
    (?P<key>[A-Za-z]{3,})\s*=\s*(?P<val>"[^"]*"|'[^']*'|[^\s,]+)
  | (?P<flag>[A-Za-z]{3,})(?P<pm>[+-])(?=[\s,]|$)
  | "(?P<dq>[^"]*)" | '(?P<sq>[^']*)' | (?P<word>[^\s,]+) )""", re.VERBOSE)


def _option(word: str) -> str | None:
    """The option a word abbreviates, in IRAF's order: 'add' is not addonly."""
    return next((name for name in OPTIONS if name.startswith(word.lower())), None)


def parse(line: str, where: str) -> tuple[list[str], dict[str, Any]]:
    """The words of a command -- field, value, comment -- and its options."""
    words: list[str] = []
    options: dict[str, Any] = {}
    at, line = 0, line.rstrip()
    while at < len(line):
        found = _WORD.match(line, at)
        if found is None:
            break
        at = found.end()
        name = found["key"] or found["flag"]
        option = _option(name) if name and words else None
        if name and option is None:
            if not words and found["word"] is None and found["key"]:
                words.append(name)                          # the field, and then its value
                at = found.start("val")
                continue
            advice.fail(f"{where}: {name!r} is not one of nhedit's options",
                        "they are " + ", ".join(OPTIONS)
                        + "; put quotes around a value that has = in it")
        if found["key"]:
            value = _literal(found["val"])
            if option in SWITCHES:
                if value.lower() not in ("yes", "no"):
                    advice.fail(f"{where}: {option} is yes or no, not {value!r}",
                                f"write {option}=yes, or {option}+")
                value = value.lower() == "yes"
            options[option] = value
        elif found["flag"]:
            if option not in SWITCHES:
                advice.fail(f"{where}: {option} takes a value, not {found['pm']}",
                            f"write {option}=...")
            options[option] = found["pm"] == "+"
        else:
            words.append(next(found[k] for k in ("dq", "sq", "word")
                              if found[k] is not None))
    if len(words) > 3:
        advice.fail(f"{where}: a field, a value and a comment, and then {words[3]!r}",
                    "put quotes around a value or a comment that has blanks")
    return words, options


def _operation(options: dict, default: str) -> str:
    """The operation of a command, in the order nhedit looks for them."""
    for name in ("add", "addonly", "delete", "rename"):
        if options.get(name):
            return name
    return "edit" if any(name in options for name in SWITCHES[:4]) else default


def commands(text: str, name: str, base: Command) -> list[Command]:
    """The command file. default_pars gives the switches of the lines after it; in IRAF, one
    that names no operation also turns off every plain edit that follows."""
    out = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        where = f"{name}, line {number}"
        words, options = parse(line, where)
        switches = {k: options[k] for k in ("update", "verify", "show") if k in options}
        operation = _operation(options, base.operation)
        if words and words[0].lower() == "default_pars":
            base = replace(base, operation=operation, **switches)
            continue
        words += [options[k] for k in ("field", "value", "comment")[len(words):]
                  if k in options]
        if not words:
            advice.fail(f"{where}: no field", "a command starts with the field to edit")
        given = dict(zip(("fields", "value", "comment"), words, strict=False))
        out.append(replace(base, operation=operation, after=options.get("after", ""),
                           before=options.get("before", ""), **switches, **given))
    return out


def textfile(path: Path) -> list[str]:
    """imrartxt: a text file as cards of HISTORY hold it, broken between words."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        out += _broken(line.expandtabs(8))
    return out


def _broken(text: str) -> list[str]:
    out = []
    text = text.rstrip()
    while len(text) > ROOM:
        at = text.rfind(" ", 1, ROOM + 1)
        at = at if text[:max(at, 0)].strip() else ROOM
        out.append(text[:at].rstrip())
        text = text[at:].lstrip()
    return [*out, text]


class _NewEdit(_Edit):
    """nhedit's edits on one header, which carry the comments along."""

    task = "nhedit"

    def __init__(self, header, label: str, command: Command, lines: list, rows: list,
                 warnings: list) -> None:
        super().__init__(header, label, command.comment, command.show, command.verify, lines,
                         rows)
        self.command, self.warnings = command, warnings

    def _comment(self, key: str) -> str:
        return "" if key.startswith("i_") else str(self.header.comments[key])

    def _said(self, value: str, comment: str) -> str:
        return _quoted(value) + (f" / {comment}" if comment else "")

    def _missing(self, field: str) -> None:
        self.rows.append(_row(self.label, field.upper(), None, "absent"))
        self.warnings.append(advice.note(
            f"parameter {self.label},{field} not found",
            "check its name with 'harwood imheader <image> --long'; --add creates it"))

    def _text(self, key: str, value: str) -> str:
        from ..core import evexpr

        return evexpr.encode(self.evaluate(key, value)) if value.startswith("(") \
            else _literal(value)

    def _pivot(self) -> int | None:
        """Where a new card goes: beside after or before, or None for the end."""
        name = self.command.after or self.command.before
        if not name:
            return None
        found = _find(self.header, name)
        if found is None:
            self.warnings.append(advice.note(
                f"{self.label} has no {name.upper()}: the new card went to the end",
                "check the name given to --after or --before"))
            return None
        return self.header.index(found) + bool(self.command.after)

    def _insert(self, cards: list) -> None:
        at = self._pivot()
        for k, card in enumerate(cards):
            self._place(None if at is None else at + k, card)

    def _place(self, at: int | None, card) -> None:
        if at is None or at >= len(self.header):
            self.header.append(card, bottom=True, end=True)
        else:
            self.header.insert(at, card)

    def _put(self, key: str, text: str, comment: str, kind: str | None = None) -> None:
        """The card with exactly this comment, its / in column 32 as IRAF has it."""
        from astropy.io import fits

        if key in self.header:
            self.header.comments[key] = ""
        _put(self.header, key, text, kind=kind)
        if not comment:
            return
        index = self.header.index(key)
        image = str(self.header.cards[index]).rstrip()
        if len(key) > 8 or len(image) > 76:                 # not a card of 80 columns
            self.header.comments[key] = comment
            return
        whole = f"{image:<30} / {comment}"
        if len(whole) > 80:
            self.warnings.append(advice.note(
                f"{self.label},{key}: the comment is too long for the card, and was cut to "
                f"{whole[len(whole) - len(comment):80]!r}", "a shorter one fits whole"))
        del self.header[index]
        self._place(index, fits.Card.fromstring(whole[:80]))

    def show(self, key: str) -> None:
        old = self._old(key)
        self.lines.append(f"{self.label},{key} = {self._said(old, self._comment(key))}")
        self.rows.append(_row(self.label, key, old if old != "" else None, "shown"))

    def change(self, key: str, value: str) -> None:
        if key.startswith("i_") and key != "i_title":
            self.lines.append(f"cannot update {self.label},{key}")
            return
        old, before = self._old(key), self._comment(key)
        text = self._text(key, value)
        if text == ".":
            text = old
        comment = before if self.comment == "." else self.comment
        said = f"{self._said(old, before)} -> "
        if self.verify:
            answer = _ask(f"{self.label},{key} ({said}{self._said(text, comment)}): ")
            if answer is None or answer in ("n", "no"):
                return
            if answer.startswith("\\"):
                text = answer[1:]
            elif answer not in ("", "y", "yes"):
                text = answer
        if self.command.update:
            if key == "i_title":                    # OBJECT, whose comment IRAF leaves
                self._put("OBJECT", text, str(self.header.comments["OBJECT"])
                          if "OBJECT" in self.header else "")
            else:
                self._put(key, text, comment)
            self.changed = True
            self.history.append(f"nhedit: {key} = {text}, was {old}")
        if self.show_lines:
            self.lines.append(f"{self.label},{key}: {said}{self._said(text, comment)}")
        self.rows.append(_row(self.label, key, old, "set"))

    def add(self, field: str, value: str) -> None:
        from astropy.io import fits

        from ..core import evexpr

        special = TEXTS.get(field.lower())
        comment = "" if self.comment == "." else self.comment
        key = field if special is not None else field.upper()
        kind, length = evexpr.lexnum(value)
        numeric = kind != evexpr.NON and length == len(value)
        if value.startswith("(") or (numeric and special is None):
            operand = self.evaluate(key, value)
        else:
            operand = evexpr.Operand("str", _literal(value))
        text = evexpr.encode(operand)
        if self.command.update and special is not None:
            if field.lower() == "add_textf":
                if not Path(text).is_file():
                    advice.fail(f"add_textf: there is no file {text}",
                                "the value of add_textf is the name of a text file",
                                FileNotFoundError)
                found = textfile(Path(text))
            else:
                found = _broken(text)
            self._insert([fits.Card.fromstring(f"{special:<8} {line}"[:80])
                          for line in found])
        elif self.command.update:
            at = self._pivot()
            self._put(key, text, comment, kind=operand.type)
            card = self.header.cards[key]
            del self.header[key]
            self._place(at, card)
            self.history.append(f"nhedit: {key} = {text}, added")
        self.changed = self.changed or self.command.update
        if self.show_lines:
            self.lines.append(f"add {self.label},{field} = {self._said(text, comment)}")
        self.rows.append(_row(self.label, key, None, "added"))

    def rename(self, key: str, value: str) -> None:
        if key.startswith("i_"):
            self.lines.append(f"cannot update {self.label},{key}")
            return
        new = self._text(key, value).upper()
        if self.verify:
            answer = _ask(f"{self.label},{key} ({key} -> {new}): ")
            if answer is None or answer in ("n", "no"):
                return
            if answer not in ("", "y", "yes"):
                new = answer.removeprefix("\\").upper()
        if not re.fullmatch(r"[A-Z0-9_-]{1,8}", new):
            advice.fail(f"{new!r} cannot be the name of a keyword",
                        "a FITS keyword has up to 8 letters, digits, - and _")
        if new in self.header and new != key:
            self.warnings.append(advice.warn(
                f"{self.label} already has {new}: {key} was not renamed. IRAF would leave "
                "two cards with one name.",
                f"delete {new} first, or choose another name"))
            self.rows.append(_row(self.label, key, None, "kept"))
            return
        if self.command.update:
            self.header.rename_keyword(key, new)
            self.changed = True
            self.history.append(f"nhedit: {key} renamed {new}")
        if self.show_lines:
            self.lines.append(f"{self.label},{key}: {key} -> {new}")
        self.rows.append(_row(self.label, key, None, f"renamed {new}"))

    def delete(self, key: str) -> None:
        if self.command.update or key.startswith("i_"):
            super().delete(key)
            return
        if self.show_lines:
            self.lines.append(f"{self.label},{key} deleted, no update")
        self.rows.append(_row(self.label, key, self._old(key), "not deleted"))

    def run(self) -> None:
        command = self.command
        if command.operation in ("add", "addonly"):
            field = command.fields.strip()
            present = None if field.lower() in TEXTS else _find(self.header, field)
            if field.lower().removeprefix("i_") in _STANDARD:
                present = "i_" + field.lower().removeprefix("i_")
            if present is None:
                self.add(field, command.value)
            elif command.operation == "add":
                self.change(present, command.value)
            else:
                self.warnings.append(advice.note(
                    f"parameter {self.label},{field} already exists",
                    "--add edits a keyword that is there as well"))
                self.rows.append(_row(self.label, present, self._old(present), "kept"))
            return
        for field in filter(None, map(str.strip, command.fields.split(","))):
            keys = _expand(self.header, field)
            if not keys:
                self._missing(field)
            for key in dict.fromkeys(keys):
                bare = key.lower().removeprefix("i_")
                key = f"i_{bare}" if bare in _STANDARD else key
                if command.printing:
                    self.show(key)
                elif command.operation == "edit":
                    self.change(key, command.value)
                else:
                    getattr(self, command.operation)(
                        *([key] if command.operation == "delete" else [key, command.value]))


class NHEditParams(TaskParams):
    images: list[str] = Field(..., description="Images to edit. Globs and @lists expand.",
                              json_schema_extra={"positional": True})
    fields: str = Field("", description="The keywords to edit, as OBJECT or 'EXPTIME,AIR*'. "
                                        "With --add also history, comment, add_blank (a "
                                        "line with no keyword) and add_textf (the lines of "
                                        "a text file).")
    value: str = Field(".", description="The new value; in parentheses, an expression over "
                                        "the header, as in hedit. A . keeps the value.")
    comment: str = Field(".", description="The new comment. A . keeps the comment, and with "
                                          "the value also . the field is only printed.")
    comfile: str = Field("", description="A file with one edit a line, in place of --fields, "
                                         "--value and --comment: "
                                         "'GAIN 2.5 \"e-/ADU\" add+ after=RDNOISE'.")
    after: str = Field("", description="Put the new card after this keyword.")
    before: str = Field("", description="Put the new card before this keyword; --after comes "
                                        "first if both are given.")
    update: bool = Field(True, description="Write the change. Off, it only shows what would "
                                           "happen.")
    add: bool = Field(False, description="Add the keyword when it is not there, and edit it "
                                         "when it is.")
    addonly: bool = Field(False, description="Add the keyword only where it is not there.")
    delete: bool = Field(False, description="Delete the keywords.")
    rename: bool = Field(False, description="Give the keyword the name in --value.")
    verify: bool = Field(False, description="Ask before each change, as IRAF does by "
                                            "default: Enter accepts, n skips, anything else "
                                            "is the value to use; q at the last question "
                                            "stops.")
    show: bool = Field(True, description="Print each change.")
    extension: int = Field(0, ge=0, description="Which HDU's header to edit, if not named "
                                                "in the image.")


@register
class NHEdit(Task[NHEditParams]):
    """IRAF's nhedit, from images/imutil/src/nhedit.x and getcmd.x: the same edits and the
    same lines printed. As hedit, it writes only valid FITS."""

    name = "nhedit"
    package = "imutil"
    description = "Edit header keywords with their comments, place cards, run a file of edits."
    Params = NHEditParams

    def _commands(self, params: NHEditParams) -> list[Command]:
        picked = {k: getattr(params, k) for k in SWITCHES[:4] if getattr(params, k)}
        base = Command("", operation=_operation(picked, "edit"), update=params.update,
                       verify=params.verify, show=params.show)
        if params.comfile.strip() not in ("", "NULL"):
            path = Path(params.comfile.strip())
            if not path.is_file():
                advice.fail(f"there is no command file {path}", "check its name",
                            FileNotFoundError)
            return commands(path.read_text(encoding="utf-8"), path.name, base)
        if not params.fields.strip():
            advice.fail("no field to edit",
                        "name it with --fields, or give a file of edits with --comfile")
        return [replace(base, fields=params.fields.strip(), value=params.value.strip(),
                        comment=params.comment, after=params.after.strip(),
                        before=params.before.strip())]

    def plan(self, params: NHEditParams) -> list[Step]:
        many = params.comfile.strip() not in ("", "NULL")
        edits = self._commands(params)
        writes = any(c.update and not c.printing for c in edits)
        return [Step("read", ", ".join(params.images), why=WHY["read"]),
                Step("edit", "; ".join(c.label for c in edits),
                     why=WHY["commands" if many else "edit"]),
                Step("write", "in place" if writes else "nothing", why=WHY["write"],
                     skipped=not writes, reason="" if writes else "only showing")]

    def execute(self, params: NHEditParams) -> TaskResult:
        from astropy.io import fits

        from ..core import images

        specs = images.expand(params.images)
        if not specs:
            raise ValueError(f"nothing matched {', '.join(params.images)}.")
        edits, steps = self._commands(params), self.plan(params)
        rows: list = []
        lines: list = []
        warnings: list = []
        changed = []
        given = [name for token in params.images for piece in images.split_list(token)
                 for name, _ in images.named(piece)]
        for spec, label in zip(specs, given, strict=True):
            extension = params.extension if spec.extension is None else spec.extension
            with fits.open(spec.path, memmap=False) as hdus:
                header = hdus[extension].header.copy()
            history, touched, verify, show = [], False, False, False
            for command in edits:
                edit = _NewEdit(header, label, command, lines, rows, warnings)
                edit.run()
                history += edit.history
                touched = touched or edit.changed
                if command.update and not command.printing:
                    verify, show = verify or command.verify, show or command.show
            if not touched:
                continue
            answer = _ask(f"update {label} ? (yes): ") if verify else ""
            if answer is None or answer.strip()[:1] not in ("", "y"):
                if (answer or "").strip().startswith("q"):
                    break
                continue
            for line in history:
                header.add_history(line)
            with fits.open(spec.path, mode="update", do_not_scale_image_data=True) as hdus:
                hdus[extension].header = header
            changed.append(Path(spec.path))
            if show:
                lines.append(f"{label} updated")
        steps[0].measured = {"images": len(specs), "edits": len(edits)}
        actions: dict[str, int] = {}
        for row in rows:
            actions[row["action"]] = actions.get(row["action"], 0) + 1
        steps[1].measured = actions
        if not params.update:
            warnings.append(advice.note(
                "--no-update was given, so nothing was written.",
                "run it again without --no-update to apply it."))
        return TaskResult(outputs=changed, steps=steps, warnings=warnings,
                          data={"text": lines, "rows": rows} if lines else {"rows": rows},
                          history=[])
