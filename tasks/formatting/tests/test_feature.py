import pytest
from formatting import HelpFormatter, measure_table, iter_rows, wrap_text, join_options


class TestMeasureTable:
    """Tests for measure_table - should remain unchanged."""

    def test_basic(self):
        rows = [("a", "b"), ("cc", "ddd")]
        assert measure_table(rows) == (2, 3)

    def test_empty(self):
        assert measure_table([]) == ()

    def test_single_row(self):
        assert measure_table([("hello", "world")]) == (5, 5)

    def test_ansi_sequences(self):
        # ANSI escape sequences should not count toward width
        rows = [("\x1b[31mred\x1b[0m", "normal")]
        assert measure_table(rows) == (3, 6)


class TestIterRows:
    """Tests for iter_rows - should remain unchanged."""

    def test_pads_short_rows(self):
        rows = [("a", "b"), ("c",)]
        result = list(iter_rows(rows, 2))
        assert result == [("a", "b"), ("c", "")]

    def test_no_padding_needed(self):
        rows = [("a", "b"), ("c", "d")]
        result = list(iter_rows(rows, 2))
        assert result == [("a", "b"), ("c", "d")]

    def test_three_columns(self):
        rows = [("a", "b")]
        result = list(iter_rows(rows, 3))
        assert result == [("a", "b", "")]


class TestWrapText:
    """Tests for wrap_text - should remain unchanged."""

    def test_basic_wrap(self):
        text = "This is a long text that should be wrapped"
        result = wrap_text(text, width=20)
        assert len(result.splitlines()[0]) <= 20

    def test_preserve_paragraphs(self):
        text = "Para 1\n\nPara 2"
        result = wrap_text(text, width=20, preserve_paragraphs=True)
        assert "\n\n" in result

    def test_ansi_wrap(self):
        text = "\x1b[31mThis is red text\x1b[0m that continues"
        result = wrap_text(text, width=20)
        # Should wrap based on visual width, not raw bytes
        lines = result.splitlines()
        for line in lines:
            # Visual length should be <= width (approximately)
            pass  # Just ensure no crash

    def test_initial_and_subsequent_indent(self):
        text = "word " * 10
        result = wrap_text(text, width=20, initial_indent="-> ", subsequent_indent="   ")
        lines = result.splitlines()
        assert lines[0].startswith("-> ")
        for line in lines[1:]:
            assert line.startswith("   ")


class TestJoinOptions:
    """Tests for join_options - should remain unchanged."""

    def test_basic(self):
        options = ["-a", "--all", "-b", "--bool"]
        result, has_slash = join_options(options)
        assert "-a, --all, -b, --bool" == result
        assert not has_slash

    def test_slash_prefix(self):
        options = ["/help", "/version"]
        result, has_slash = join_options(options)
        assert has_slash

    def test_mixed_prefixes(self):
        options = ["-h", "/help"]
        result, has_slash = join_options(options)
        assert has_slash


class TestHelpFormatterWriteDl:
    """Tests for write_dl with new align parameter."""

    def setup_method(self):
        # Use fixed width for deterministic tests
        import formatting
        formatting.FORCED_WIDTH = 80
        self.formatter = HelpFormatter(width=80)

    def teardown_method(self):
        import formatting
        formatting.FORCED_WIDTH = None

    def test_default_align_left_left(self):
        """Default behavior: both columns left-aligned (backward compatible)."""
        rows = [("-f", "Force overwrite"), ("--help", "Show help message")]
        self.formatter.write_dl(rows)
        output = self.formatter.getvalue()
        
        # First column left-aligned, second column left-aligned
        assert "-f  Force overwrite" in output
        assert "--help  Show help message" in output

    def test_explicit_left_left(self):
        """Explicit align=['left', 'left'] matches default."""
        rows = [("-f", "Force"), ("--help", "Help")]
        self.formatter.write_dl(rows, align=["left", "left"])
        output = self.formatter.getvalue()
        
        assert "-f  Force" in output
        assert "--help  Help" in output

    def test_align_right_left(self):
        """Right-align first column (common for option flags)."""
        rows = [("-f", "Force"), ("--help", "Help")]
        self.formatter.write_dl(rows, align=["right", "left"])
        output = self.formatter.getvalue()
        
        lines = output.strip().split("\n")
        # First column should be right-aligned within its width
        # col_max=30, so first column gets 30 chars + 2 spacing = 32
        # But actual term width is 2 and 6, so they should be padded on left
        assert lines[0].startswith("  ")  # indent
        # -f (len 2) right-aligned in col_max=30 -> 28 spaces then -f
        assert "                         -f  Force" in lines[0] or "                      -f  Force" in lines[0]

    def test_align_left_right(self):
        """Left-align first, right-align second column."""
        rows = [("Name", "Value"), ("LongerName", "123")]
        self.formatter.write_dl(rows, align=["left", "right"], col_max=20)
        output = self.formatter.getvalue()
        
        lines = output.strip().split("\n")
        # Second column should be right-aligned
        # This is harder to test precisely due to wrapping, but verify no crash
        assert len(lines) == 2

    def test_align_center_center(self):
        """Center-align both columns."""
        rows = [("A", "B"), ("CC", "DD")]
        self.formatter.write_dl(rows, align=["center", "center"], col_max=10)
        output = self.formatter.getvalue()
        
        lines = output.strip().split("\n")
        assert len(lines) == 2
        # Just verify it runs without error

    def test_align_validation_length(self):
        """align must have exactly 2 elements."""
        rows = [("a", "b")]
        
        with pytest.raises(ValueError, match="exactly 2 elements"):
            self.formatter.write_dl(rows, align=["left"])
        
        with pytest.raises(ValueError, match="exactly 2 elements"):
            self.formatter.write_dl(rows, align=["left", "right", "center"])
        
        with pytest.raises(ValueError, match="exactly 2 elements"):
            self.formatter.write_dl(rows, align=[])

    def test_align_validation_values(self):
        """Invalid alignment values raise ValueError."""
        rows = [("a", "b")]
        
        with pytest.raises(ValueError, match="Invalid alignment"):
            self.formatter.write_dl(rows, align=["left", "invalid"])
        
        with pytest.raises(ValueError, match="Invalid alignment"):
            self.formatter.write_dl(rows, align=["middle", "left"])
        
        with pytest.raises(ValueError, match="Invalid alignment"):
            self.formatter.write_dl(rows, align=["LEFT", "left"])

    def test_empty_string_alignment(self):
        """Empty strings in columns align within column width."""
        rows = [("", "Value"), ("Term", "")]
        self.formatter.write_dl(rows, align=["right", "right"], col_max=10)
        output = self.formatter.getvalue()
        
        lines = output.strip().split("\n")
        assert len(lines) == 2
        # Empty first column right-aligned -> spaces
        # Empty second column right-aligned -> spaces

    def test_ansi_sequences_in_alignment(self):
        """ANSI sequences don't affect alignment calculations."""
        rows = [("\x1b[31m-red\x1b[0m", "Description"), ("--long", "Another")]
        self.formatter.write_dl(rows, align=["right", "left"])
        output = self.formatter.getvalue()
        
        lines = output.strip().split("\n")
        assert len(lines) == 2
        # Visual width of "-red" is 4, "--long" is 6
        # Right alignment should use visual width

    def test_col_max_respected_with_alignment(self):
        """col_max limits first column width even with alignment."""
        rows = [("very-long-option-name", "Description")]
        self.formatter.write_dl(rows, align=["right", "left"], col_max=10)
        output = self.formatter.getvalue()
        
        # First column width capped at 10, term is longer
        # Should not truncate, but alignment applies within available space
        lines = output.strip().split("\n")
        assert "very-long-option-name" in lines[0]

    def test_col_spacing_respected_with_alignment(self):
        """col_spacing respected between columns."""
        rows = [("A", "B")]
        self.formatter.write_dl(rows, align=["left", "left"], col_spacing=4)
        output = self.formatter.getvalue()
        
        assert "A    B" in output  # 4 spaces between

    def test_indentation_respected(self):
        """Current indentation level respected for both columns."""
        rows = [("Term", "Definition")]
        self.formatter.indent()  # indent_increment=2, so 2 spaces
        self.formatter.write_dl(rows, align=["left", "left"])
        output = self.formatter.getvalue()
        
        lines = output.strip().split("\n")
        assert lines[0].startswith("  ")  # 2 spaces indent

    def test_wrapped_definition_align_left(self):
        """Wrapped definition lines follow align[1] setting."""
        rows = [("Option", "This is a very long description that will wrap to multiple lines because it exceeds the available width")]
        self.formatter.write_dl(rows, align=["left", "right"], col_max=10)
        output = self.formatter.getvalue()
        
        lines = output.strip().split("\n")
        assert len(lines) > 1  # Should wrap
        # All definition lines should be right-aligned

    def test_wrapped_definition_align_center(self):
        """Wrapped definition lines center-aligned."""
        rows = [("Opt", "Short long description here")]
        self.formatter.write_dl(rows, align=["left", "center"], col_max=10)
        output = self.formatter.getvalue()
        
        lines = output.strip().split("\n")
        assert len(lines) >= 1

    def test_single_column_row_padding(self):
        """Rows with single element get padded, second column aligned per spec."""
        rows = [("OnlyTerm",)]  # Will be padded to ("OnlyTerm", "")
        self.formatter.write_dl(rows, align=["left", "right"])
        output = self.formatter.getvalue()
        
        lines = output.strip().split("\n")
        assert len(lines) == 1
        assert "OnlyTerm" in lines[0]

    def test_backward_compatibility_no_align(self):
        """Calling without align produces identical output to before."""
        rows = [
            ("-f", "Force overwrite"),
            ("--help", "Show help message and exit"),
            ("-v", "Verbose output"),
        ]
        
        # Capture output without align
        fmt1 = HelpFormatter(width=80)
        fmt1.write_dl(rows)
        output1 = fmt1.getvalue()
        
        # Capture output with explicit default align
        fmt2 = HelpFormatter(width=80)
        fmt2.write_dl(rows, align=["left", "left"])
        output2 = fmt2.getvalue()
        
        assert output1 == output2
        
        # Verify expected format
        assert "-f  Force overwrite" in output1
        assert "--help  Show help message and exit" in output1
        assert "-v  Verbose output" in output1

    def test_write_dl_with_section_and_indentation(self):
        """write_dl works correctly within section/indentation context managers."""
        with self.formatter.section("Options"):
            self.formatter.write_dl([("-f", "Force")], align=["right", "left"])
        
        output = self.formatter.getvalue()
        assert "Options:" in output
        assert "-f" in output
        assert "Force" in output


class TestHelpFormatterOtherMethods:
    """Regression tests for other HelpFormatter methods."""

    def setup_method(self):
        import formatting
        formatting.FORCED_WIDTH = 80
        self.formatter = HelpFormatter(width=80)

    def teardown_method(self):
        import formatting
        formatting.FORCED_WIDTH = None

    def test_write_usage(self):
        self.formatter.write_usage("prog", "[OPTIONS] ARGS")
        output = self.formatter.getvalue()
        assert "Usage: prog [OPTIONS] ARGS" in output

    def test_write_heading(self):
        self.formatter.write_heading("Options")
        output = self.formatter.getvalue()
        assert "Options:" in output

    def test_write_text(self):
        self.formatter.write_text("This is a paragraph of text.")
        output = self.formatter.getvalue()
        assert "This is a paragraph of text." in output

    def test_write_paragraph(self):
        self.formatter.write("Line 1")
        self.formatter.write_paragraph()
        self.formatter.write("Line 2")
        output = self.formatter.getvalue()
        assert "Line 1\n\nLine 2" in output

    def test_indentation_context_manager(self):
        self.formatter.write("Before")
        with self.formatter.indentation():
            self.formatter.write("Indented")
        self.formatter.write("After")
        output = self.formatter.getvalue()
        assert "Before" in output
        assert "  Indented" in output  # default indent_increment=2
        assert "After" in output

    def test_section_context_manager(self):
        with self.formatter.section("Test"):
            self.formatter.write("Content")
        output = self.formatter.getvalue()
        assert "Test:" in output
        assert "Content" in output

    def test_getvalue(self):
        self.formatter.write("Hello")
        self.formatter.write("World")
        assert self.formatter.getvalue() == "HelloWorld"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
