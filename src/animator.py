"""Terminal chat-style animation for the function calling pipeline.

Layout
------
  User prompts appear in a right-aligned cyan bubble.
  LLM responses stream token-by-token in a left-aligned yellow bubble.

Example output
--------------

                          ╭──────────────────────────────────────────╮
                     You  │ What is the sum of 2 and 3?              │
                          ╰──────────────────────────────────────────╯

  ╭─── fn_add_numbers ───────────────────────────────────────────────╮
  │ {                                                                │
  │ "a": 2.█                                                         │
  ╰──────────────────────────────────────────────────────────────────╯
"""

import sys
import time
import textwrap
import threading
from typing import Optional


# ── ANSI escape codes ──────────────────────────────────────────────────────
_R = "\033[0m"         # reset all attributes
_B = "\033[1m"         # bold
_D = "\033[2m"         # dim
_CYAN = "\033[96m"     # bright cyan   – user bubble content
_GREEN = "\033[92m"    # bright green  – function name / success icon
_YELLOW = "\033[93m"   # bright yellow – LLM output stream
_MAGENTA = "\033[35m"  # magenta       – blinking cursor █
_RED = "\033[91m"      # bright red    – error / failure icon
_ERASE = "\033[K"      # erase to end of line

# ── Layout constants ───────────────────────────────────────────────────────
TERM_WIDTH: int = 74     # total visible width of both bubbles
USER_INNER: int = 42     # visible content width inside the user bubble
LLM_INNER: int = 60      # visible content width inside the LLM bubble

# ── Spinner ────────────────────────────────────────────────────────────────
_SPINNER_FRAMES: list[str] = [
    "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏",
]
_TICK: float = 0.08       # seconds per spinner frame

# ── Streaming effect ───────────────────────────────────────────────────────
TOKEN_DELAY: float = 0.012  # seconds per character during streaming


# ── Public helpers ─────────────────────────────────────────────────────────

def print_banner() -> None:
    """Print a styled startup banner to stdout."""
    bar = "─" * (TERM_WIDTH - 2)
    title = "call me maybe  —  LLM function calling".center(TERM_WIDTH - 2)
    sub = "constrained decoding  ·  Qwen / Qwen3-0.6B".center(TERM_WIDTH - 2)
    print(
        f"\n{_CYAN}{_B}╔{bar}╗\n"
        f"║{title}║\n"
        f"╚{bar}╝{_R}\n"
        f"{_D}  {sub}{_R}\n"
    )


# ── ChatDisplay ────────────────────────────────────────────────────────────

class ChatDisplay:
    """Manage the terminal chat UI for the function calling pipeline.

    Usage::

        display = ChatDisplay()
        display.print_banner()
        for i, prompt in enumerate(prompts, 1):
            display.show_separator(i, total)
            display.show_user_bubble(prompt.prompt)

            display.start_spinner("Selecting function")
            fn = select_function(...)
            display.stop_spinner(label=fn.name)

            decoder.set_token_callback(display.on_token)
            display.start_llm_bubble(fn.name)
            params = decoder.generate(...)
            display.finish_llm_bubble()
            decoder.set_token_callback(None)
    """

    def __init__(self) -> None:
        """Initialise with an empty line buffer and no spinner thread."""
        self._cur_line: str = ""
        self._spin_stop: threading.Event = threading.Event()
        self._spin_thread: Optional[threading.Thread] = None
        self._spin_t0: float = 0.0

    # ── Banner ─────────────────────────────────────────────────────────────

    def print_banner(self) -> None:
        """Print the startup banner (delegates to module-level helper)."""
        print_banner()

    # ── Conversation separator ─────────────────────────────────────────────

    def show_separator(self, index: int, total: int) -> None:
        """Print a thin horizontal rule between conversations.

        Args:
            index: 1-based position of the current prompt.
            total: Total number of prompts being processed.
        """
        print(f"\n{_D}{'─' * TERM_WIDTH}{_R}")
        print(f"  {_D}[{index} / {total}]{_R}\n")

    # ── User bubble (right-aligned) ────────────────────────────────────────

    def show_user_bubble(self, text: str) -> None:
        """Render the user prompt in a right-aligned cyan bubble.

        Args:
            text: The original natural-language prompt.
        """
        w = USER_INNER
        lines = textwrap.wrap(text, w) or [text[:w]]
        top = f"╭{'─' * (w + 2)}╮"
        bot = f"╰{'─' * (w + 2)}╯"
        # Right-align: pad left so the right edge aligns with TERM_WIDTH.
        pad = " " * (TERM_WIDTH - w - 4)

        print(f"{pad}{_D}You{_R}")
        print(f"{pad}{top}")
        for ln in lines:
            print(f"{pad}│ {_CYAN}{ln.ljust(w)}{_R} │")
        print(f"{pad}{bot}")
        print()

    # ── Spinner (runs in a background daemon thread) ───────────────────────

    def start_spinner(self, message: str) -> None:
        """Start a non-blocking braille dot spinner in a background thread.

        Args:
            message: Label shown next to the spinner frame.
        """
        self._spin_stop.clear()
        self._spin_t0 = time.time()
        self._spin_thread = threading.Thread(
            target=self._spin_loop,
            args=(message,),
            daemon=True,
        )
        self._spin_thread.start()

    def stop_spinner(self, success: bool = True, label: str = "") -> None:
        """Stop the spinner and print a final status line.

        Args:
            success: True → green ✔, False → red ✘.
            label:   Optional text appended after the elapsed time.
        """
        self._spin_stop.set()
        if self._spin_thread:
            self._spin_thread.join()
        elapsed = time.time() - self._spin_t0
        sys.stdout.write(f"\r{_ERASE}")
        icon = f"{_GREEN}✔{_R}" if success else f"{_RED}✘{_R}"
        suffix = f"  {_D}{label}{_R}" if label else ""
        print(f"  {icon}  {_D}{elapsed:.2f}s{_R}{suffix}")
        sys.stdout.flush()

    def _spin_loop(self, message: str) -> None:
        """Background thread: redraws the spinner frame every _TICK seconds."""
        i = 0
        while not self._spin_stop.is_set():
            frame = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
            elapsed = time.time() - self._spin_t0
            sys.stdout.write(
                f"\r  {_CYAN}{frame}{_R}  {_B}{message}{_R}"
                f"  {_D}{elapsed:.1f}s{_R}"
            )
            sys.stdout.flush()
            time.sleep(_TICK)
            i += 1

    # ── LLM response bubble (left-aligned, streaming) ─────────────────────

    def start_llm_bubble(self, function_name: str) -> None:
        """Print the top border of the LLM bubble with the function name.

        Args:
            function_name: The selected function (shown in the border).
        """
        w = LLM_INNER
        max_fn = w - 6          # leave room for at least 3 dashes each side
        fn = function_name[:max_fn]
        label = f" {fn} "
        dashes = w + 2 - len(label)
        l_d = max(3, dashes // 2)
        r_d = max(3, dashes - l_d)
        top = f"╭{'─' * l_d}{_GREEN}{_B}{label}{_R}{'─' * r_d}╮"
        print(f"  {top}")
        self._cur_line = ""

    def on_token(self, text: str) -> None:
        """Stream a decoded token into the LLM bubble, character by character.

        Newlines in *text* trigger a complete line flush and start a new one.
        Every other character is appended to the current partial line, which
        is reprinted with a blinking cursor after each character.

        Args:
            text: The decoded string of the newly generated token.
        """
        w = LLM_INNER
        for ch in text:
            if ch == "\n":
                # ── Flush completed line ───────────────────────────────────
                padded = self._cur_line.ljust(w)
                sys.stdout.write(
                    f"\r  │ {_YELLOW}{padded}{_R} │\n"
                )
                sys.stdout.flush()
                self._cur_line = ""
            else:
                # ── Append char and redraw partial line with cursor ────────
                self._cur_line += ch
                cursor = f"{_MAGENTA}█{_R}"
                trailing = " " * max(0, w - len(self._cur_line) - 1)
                sys.stdout.write(
                    f"\r  │ {_YELLOW}{self._cur_line}{_R}"
                    f"{cursor}{trailing} │"
                )
                sys.stdout.flush()
                time.sleep(TOKEN_DELAY)

    def finish_llm_bubble(self) -> None:
        """Flush any remaining partial line and print the bottom border."""
        w = LLM_INNER
        if self._cur_line:
            padded = self._cur_line.ljust(w)
            sys.stdout.write(f"\r  │ {_YELLOW}{padded}{_R} │\n")
            sys.stdout.flush()
            self._cur_line = ""
        print(f"  ╰{'─' * (w + 2)}╯\n")
