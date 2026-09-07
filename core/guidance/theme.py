"""A customer's colours, constrained by what a projector on a lit bench can actually show.

Branding sells the product and is also where legibility gets quietly destroyed. A customer
whose palette is two similar greys will hand them over in good faith, and the result is a
station nobody can read at arm's length under factory lighting. So a theme is validated, not
merely accepted, and the validation names both numbers so the answer is arguable.

Two things are deliberately **not** themeable, and `validate_theme` cannot make them so:

**Warning styling.** A warning that blends into the customer's palette is a safety problem,
not an aesthetic one. `WARNING_TEXT_RGB` and `WARNING_BACKGROUND_RGB` are fixed here and the
renderer reads them from this module rather than from the `Theme`.

**Part-state distinction.** Stage 5 Task 5 gives every `PartState` a stroke colour *and* a
dash pattern, because hue alone is not a channel on a green workbench. Those live in
`core.guidance.render` and take no theme argument: a monochrome theme must still leave staged
and installed parts distinguishable, and the only way to guarantee that is for the theme not
to reach them.

The contrast maths is WCAG 2.1 relative luminance. It is a model of a screen, not of a
projector on a scratched steel bench — so treat 4.5:1 as a floor that catches the obviously
unreadable, not as proof that anything above it is fine.
"""

from __future__ import annotations

from dataclasses import dataclass

RGB = tuple[int, int, int]

MIN_CONTRAST_RATIO = 4.5
# Below this, `accent_rgb` is not an accent — it is `primary_rgb` with rounding. A theme
# that fails here is readable; what it cannot do is distinguish anything by accent, so the
# customer is told rather than shipped a station where one of their two brand colours does
# nothing.
MIN_ACCENT_RATIO = 1.4

CHANNEL_MAX = 255.0
# sRGB → linear light, and the WCAG offset that keeps the ratio finite for pure black.
GAMMA_THRESHOLD = 0.03928
GAMMA_DIVISOR = 12.92
GAMMA_OFFSET = 0.055
GAMMA_SCALE = 1.055
GAMMA_EXPONENT = 2.4
LUMINANCE_OFFSET = 0.05
LUMINANCE_WEIGHTS = (0.2126, 0.7152, 0.0722)

WARNING_TEXT_RGB: RGB = (16, 16, 16)
WARNING_BACKGROUND_RGB: RGB = (255, 210, 74)

# The projector draws on a surface that reflects ambient light too, so a panel is a dark
# translucent wash rather than opaque black: an opaque panel hides the desk under it, and the
# operator needs to see their own hands.
PANEL_ALPHA = 0.86


class ThemeUnreadable(ValueError):
    """A theme that would make the station harder to read. Raised with both ratios."""


@dataclass(frozen=True)
class Theme:
    """A customer's palette. `logo_hash` is a content hash, never a path or bytes."""

    logo_hash: str | None
    primary_rgb: RGB
    accent_rgb: RGB
    text_rgb: RGB
    background_rgb: RGB


DEFAULT_THEME = Theme(
    logo_hash=None,
    primary_rgb=(74, 163, 255),
    accent_rgb=(127, 224, 127),
    text_rgb=(255, 255, 255),
    background_rgb=(12, 12, 12),
)


def _linear(channel: int) -> float:
    value = channel / CHANNEL_MAX
    if value <= GAMMA_THRESHOLD:
        return value / GAMMA_DIVISOR
    return float(((value + GAMMA_OFFSET) / GAMMA_SCALE) ** GAMMA_EXPONENT)


def relative_luminance(rgb: RGB) -> float:
    return sum(weight * _linear(channel) for weight, channel in zip(LUMINANCE_WEIGHTS, rgb, strict=True))


def contrast_ratio(first: RGB, second: RGB) -> float:
    """WCAG 2.1 contrast ratio, between 1.0 (identical) and 21.0 (black on white)."""
    lighter = max(relative_luminance(first), relative_luminance(second))
    darker = min(relative_luminance(first), relative_luminance(second))
    return (lighter + LUMINANCE_OFFSET) / (darker + LUMINANCE_OFFSET)


def validate_theme(theme: Theme) -> None:
    """Raise `ThemeUnreadable` when the palette would cost legibility or distinction."""
    text = contrast_ratio(theme.text_rgb, theme.background_rgb)
    if text < MIN_CONTRAST_RATIO:
        raise ThemeUnreadable(
            f"text {theme.text_rgb} on background {theme.background_rgb} has a contrast ratio of "
            f"{text:.2f}:1, below the {MIN_CONTRAST_RATIO}:1 a projected station needs"
        )
    accent = contrast_ratio(theme.accent_rgb, theme.primary_rgb)
    if accent < MIN_ACCENT_RATIO:
        raise ThemeUnreadable(
            f"accent {theme.accent_rgb} is indistinguishable from primary {theme.primary_rgb} "
            f"(ratio {accent:.2f}:1, below {MIN_ACCENT_RATIO}:1), so nothing the accent marks "
            f"would read as marked"
        )


def css_rgb(rgb: RGB) -> str:
    return f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})"


def css_rgba(rgb: RGB, alpha: float) -> str:
    return f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {alpha})"


def panel_background(theme: Theme) -> str:
    return css_rgba(theme.background_rgb, PANEL_ALPHA)


def panel_text(theme: Theme) -> str:
    return css_rgb(theme.text_rgb)


def accent(theme: Theme) -> str:
    return css_rgb(theme.accent_rgb)
