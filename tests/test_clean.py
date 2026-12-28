from enricher.clean import build_context, estimate_tokens, html_to_markdown


def test_boilerplate_is_removed() -> None:
    md = html_to_markdown("<nav>Menu</nav><script>x()</script><h1>Hi</h1>")
    assert "Hi" in md and "Menu" not in md and "x()" not in md


def test_estimate_rounds_up() -> None:
    assert estimate_tokens("abcd") == 2


def test_context_fits_budget_and_keeps_every_page() -> None:
    ctx = build_context({"https://a.co/1": "one " * 20000, "https://a.co/2": "two"})
    assert estimate_tokens(ctx) <= 4500
    assert "SOURCE: https://a.co/1" in ctx and "SOURCE: https://a.co/2" in ctx
    assert len(ctx) > 4000 * 3.5  # unused space went to the longer page


def test_repeated_lines_appear_once() -> None:
    ctx = build_context({"https://a.co/1": "Footer line\nalpha", "https://a.co/2": "Footer line\nbeta"})
    assert ctx.count("Footer line") == 1 and "beta" in ctx
