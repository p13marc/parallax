# Icons

Material Symbols, **Rounded** style, 24 px, weight 400 (`*_fill1` = filled
variant), from <https://github.com/google/material-design-icons> under
`symbols/web/<name>/materialsymbolsrounded/`. Apache License 2.0 — see
`LICENSE` in this directory.

They are embedded with `include_bytes!` (`src/ui/icons.rs`) and recoloured at
draw time, so the files keep Google's default (black) fill.

| File | Upstream name |
|------|---------------|
| `play.svg` | `play_arrow_fill1` |
| `pause.svg` | `pause_fill1` |
| `volume_up.svg`, `volume_down.svg`, `volume_off.svg` | `*_fill1` |
| `settings.svg`, `videocam.svg` | `*_fill1` |
| `skip_next.svg`, `skip_previous.svg`, `info.svg` | `*_fill1` |
| `account_circle.svg` | `account_circle_fill1` |
| everything else | same name, outlined |
