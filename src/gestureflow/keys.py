"""Send presentation keystrokes to the foreground window."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Command:
    gesture: str
    name: str
    key: str
    modifiers: tuple[str, ...] = ()


def parse_commands(cfg_commands: dict) -> dict[str, Command]:
    return {g: Command(g, c["name"], c["key"], tuple(c.get("modifiers", ())))
            for g, c in cfg_commands.items()}


def _resolve(name: str):
    from pynput.keyboard import Key, KeyCode

    if hasattr(Key, name):
        return getattr(Key, name)
    if len(name) == 1:
        return KeyCode.from_char(name)
    raise ValueError(f"unknown key '{name}'")


class KeySender:
    """Presses ``modifiers + key``. ``controller`` can be replaced in tests."""

    def __init__(self, controller=None, dry_run: bool = False):
        if controller is None and not dry_run:
            from pynput.keyboard import Controller
            controller = Controller()
        self.controller = controller
        self.dry_run = dry_run
        self.sent: list[str] = []

    def send(self, cmd: Command) -> None:
        combo = "+".join((*cmd.modifiers, cmd.key))
        self.sent.append(combo)
        if self.dry_run:
            return
        mods = [_resolve(m) for m in cmd.modifiers]
        key = _resolve(cmd.key)
        for m in mods:
            self.controller.press(m)
        try:
            self.controller.press(key)
            self.controller.release(key)
        finally:
            for m in reversed(mods):
                self.controller.release(m)
