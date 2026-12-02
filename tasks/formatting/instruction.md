# Task: Add Element-Specific Styling Callbacks to HelpFormatter

## Overview
Modify `formatting.py` to add optional styling callbacks to the `HelpFormatter` class. These callbacks allow customizing the rendering of specific help elements (headings, usage, option terms, descriptions, sections) without subclassing.

## Requirements

### API Changes
Add the following optional parameters to `HelpFormatter.__init__`:
- `style_heading: Callable[[str], str] | None = None` - styles section headings
- `style_usage: Callable[[str], str] | None = None` - styles usage lines
- `style_option_term: Callable[[str], str] | None = None` - styles option/command names (first column in definition lists)
- `style_option_description: Callable[[str], str] | None = None` - styles option/command descriptions (second column)
- `style_section: Callable[[str], str] | None = None` - styles section headings from the `section()` context manager

### Behavior
1. Each callback receives plain text and returns styled text (e.g., with ANSI escape codes)
2. Callbacks are optional; `None` means no styling (current behavior preserved)
3. `wrap_text` already correctly measures visible width ignoring ANSI sequences via `term_len`, so styled output wraps correctly
4. Styling applies to the *rendered* text, not the raw input
5. **Width calculation**: `measure_table` uses `term_len` on *unstyled* terms (correct—width should be based on visible content). Styling is applied *after* width measurement.

### Element Coverage
| Element | Method | Callback Param |
|---------|--------|----------------|
| Section headings | `write_heading` | `style_heading` |
| Usage lines | `write_usage` | `style_usage` |
| Option/command names (col 1) | `write_dl` | `style_option_term` |
| Option/command descriptions (col 2) | `write_dl` | `style_option_description` |
| Section context manager | `section()` | `style_section` |

### Edge Cases to Handle
1. **ANSI in callbacks**: Callbacks may return text with ANSI sequences. `wrap_text` handles this via `term_len`.
2. **Multi-line descriptions**: `style_option_description` receives the full description text *before* wrapping. The callback should style the whole block; individual wrapped lines inherit styling.
3. **Empty/None callbacks**: Gracefully fall back to plain text.
4. **Nested sections**: `style_section` applies to each section heading independently.
5. **Backward compatibility**: All new params default to `None`; existing code works unchanged.

## Implementation Notes
- Store callbacks as instance attributes in `__init__`
- Create a small helper method like `_style(text, callback)` to apply callback if not None
- Apply styling at the point of writing, after layout calculations
- For `write_dl`: style the term before writing, style the description before wrapping
- For `section()`: the heading passed to `write_heading` should be styled via `style_section` (not `style_heading`)

## Regression Checks (Must Pass)
All existing functionality must remain byte-for-byte identical when callbacks are `None`:
- Default construction `HelpFormatter()`
- `write_usage` with/without args, long/short prefix
- `write_heading` indentation and colon suffix
- `write_text` paragraph preservation, `\b` blocks
- `write_dl` column alignment, wrapping, `col_max`, `col_spacing`
- `measure_table` / `iter_rows` (pure functions, unchanged)
- `wrap_text` ANSI-aware width measurement
- `section()` / `indentation()` context managers
- `getvalue()` buffer concatenation
- `join_options` sorting and slash detection
- Terminal width detection, `FORCED_WIDTH`, `max_width` clamping

## Testing
Write tests in `tests/test_feature.py` that verify:
1. Each callback is invoked with correct text
2. Styled output appears in buffer
3. Wrapping still respects visible width with ANSI codes
4. Edge case: styled term longer than `col_max` still wraps description correctly
5. All existing behavior preserved (run existing tests if any)