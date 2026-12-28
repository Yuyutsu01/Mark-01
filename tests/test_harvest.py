from enricher.harvest import harvest_emails, harvest_linkedin


def test_only_company_emails_are_kept() -> None:
    html = '<a href="mailto:Info@postman.com?subject=x">m</a> you@example.com'
    assert harvest_emails(html, {"postman.com"}) == ["info@postman.com"]


def test_cloudflare_hidden_email_is_decoded() -> None:
    html = '<span data-cfemail="422302206c212d"></span>'
    assert harvest_emails(html, {"b.co"}) == ["a@b.co"]


def test_company_linkedin_page_is_not_a_person() -> None:
    html = '<a href="https://www.linkedin.com/company/vapi-ai">LinkedIn</a>'
    assert harvest_linkedin(html) == []


def test_profile_link_takes_the_name_from_its_card() -> None:
    html = ('<ul><li><h3>Jane Doe</h3><a href="https://linkedin.com/in/jd1?utm=1">in</a></li>'
            '<li><h3>Sam Lee</h3><a href="https://linkedin.com/in/sl2">in</a></li></ul>')
    links = harvest_linkedin(html)
    assert [link.url for link in links] == ["https://www.linkedin.com/in/jd1",
                                           "https://www.linkedin.com/in/sl2"]
    assert "Jane Doe" in links[0].context and "Sam Lee" not in links[0].context


def test_script_escapes_do_not_leak_into_addresses() -> None:
    html = r'<script>{"body":"\u003einfo@postman.com\u003c/a\u003e"}</script>'
    assert harvest_emails(html, {"postman.com"}) == ["info@postman.com"]
