from enricher.discover import guess_urls, rank_links

HOME = """<a href="/pricing">Pricing</a><a href="/about">About us</a>
<a href="https://other.com/about">About</a><a href="/login">Log in to your company</a>
<a href="/deck.pdf">Company deck</a><a href="/">Home</a>"""


def test_about_ranks_above_pricing_and_external_links_are_skipped() -> None:
    urls = [link.url for link in rank_links(HOME, "https://a.co/", {"a.co"})]
    assert urls == ["https://a.co/about", "https://a.co/pricing"]


def test_contact_text_on_subdomain_is_found() -> None:
    html = '<a href="https://docs.vapi.ai/support">Contact</a>'
    assert rank_links(html, "https://vapi.ai/", {"vapi.ai"})[0].score == 7


def test_same_page_is_listed_once() -> None:
    html = '<a href="/about/">A</a><a href="/about#team">B</a>'
    assert len(rank_links(html, "https://a.co/", {"a.co"})) == 1


def test_next_page_link_scores_eight() -> None:
    html = '<a rel="next" href="/list?page=2">more</a>'
    assert rank_links(html, "https://a.co/list", {"a.co"})[0].score == 8


def test_guesses_only_cover_missing_types() -> None:
    found = rank_links(HOME, "https://a.co/", {"a.co"})
    assert guess_urls("a.co", found) == ["https://a.co/team", "https://a.co/company",
                                         "https://a.co/contact"]


def test_last_path_segment_decides_under_a_company_folder() -> None:
    html = ('<a href="/company/careers">Careers</a><a href="/company/contact-us">Contact us</a>'
            '<a href="/company/about-acme">About</a><a href="/company/press">Press</a>')
    scores = {link.url.rsplit("/", 1)[-1]: link.score
              for link in rank_links(html, "https://a.co/", {"a.co"})}
    assert scores == {"about-acme": 9, "contact-us": 7, "press": 3, "careers": 2}


def test_docs_and_blog_articles_rank_low() -> None:
    html = ('<a href="https://docs.a.co/billing/pricing-plans">Success packages for your team</a>'
            '<a href="/blog/how-our-team-ships">How our team ships</a>')
    assert [link.score for link in rank_links(html, "https://a.co/", {"a.co"})] == [1, 1]
