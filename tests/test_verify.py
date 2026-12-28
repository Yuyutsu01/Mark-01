from enricher.models import LinkedInLink, LLMPerson
from enricher.verify import explain_rejections, trim_to_two_sentences, verify_people

ABOUT = "https://a.co/about"
TEAM = "https://a.co/team"
PAGES = {
    ABOUT: "# Leaders\n**Jane  Doe**, CEO\nSam Lee leads design.\nBacked by Ivy Stone, Partner.\n"
           "'Great tool' Cal Ray, CTO of Other Inc.\nAnn Poe is a founder.",
    TEAM: "Jane Doe\nMeet the team",
}


def person(name: str, role: str | None = None, affiliation: str = "company",
           evidence: str | None = None, url: str = ABOUT) -> LLMPerson:
    return LLMPerson(name=name, role=role, affiliation=affiliation,
                     evidence=evidence or name, source_url=url)


investor = person("Ivy Stone", "Partner", "investor")
customer = person("Cal Ray", "CTO", "customer")
invented_ceo = person("Alex Fake", "CEO")
jane_doe = person("Jane Doe", "CEO", evidence="Jane Doe, CEO")
sam_lee = person("Sam Lee")


def test_investors_and_customers_are_dropped() -> None:
    assert verify_people([investor, customer], PAGES, []) == []


def test_person_missing_from_page_is_dropped() -> None:
    assert verify_people([invented_ceo], PAGES, []) == []


def test_invented_evidence_is_dropped() -> None:
    assert verify_people([person("Sam Lee", evidence="Sam Lee, our president")], PAGES, []) == []


def test_role_missing_from_page_becomes_null() -> None:
    assert verify_people([person("Ann Poe", "Chief Wizard")], PAGES, [])[0].role is None


def test_linkedin_link_must_match_the_name() -> None:
    links = [LinkedInLink(url="https://www.linkedin.com/in/jane-doe", context="Jane Doe")]
    leaders = verify_people([jane_doe, sam_lee], PAGES, links)
    assert leaders[0].linkedin_url == links[0].url
    assert leaders[0].linkedin_via == "website"
    assert leaders[1].linkedin_url is None


def test_same_person_on_two_pages_appears_once() -> None:
    leaders = verify_people([person("Jane Doe", url=TEAM), jane_doe], PAGES, [])
    assert len(leaders) == 1 and leaders[0].role == "CEO"


def test_at_most_fifteen_people() -> None:
    names = [f"Person Number{chr(65 + i)}" for i in range(20)]
    pages = {ABOUT: "\n".join(names)}
    assert len(verify_people([person(n) for n in names], pages, [])) == 15


def test_rejection_says_why() -> None:
    assert explain_rejections([invented_ceo], PAGES) == ["Alex Fake: name not found on the page"]


def test_overview_is_cut_to_two_sentences() -> None:
    assert trim_to_two_sentences("One. Two. Three.") == "One. Two."


def test_typographic_dashes_do_not_reject_real_evidence() -> None:
    pages = {ABOUT: "Abhi Rao, the CEO and co-founder, started it."}
    model = person("Abhi Rao", "CEO and co\u2011founder",
                   evidence="Abhi Rao, the CEO and co\u2011founder")
    [leader] = verify_people([model], pages, [])
    assert leader.role == "CEO and co-founder"


QUOTE = 'Ring says "it works and our scores improved."\nJason Mit\nVP of Software'


def test_name_signing_a_testimonial_is_dropped() -> None:
    pages = {ABOUT: QUOTE}
    mislabelled = person("Jason Mit", "VP of Software")
    assert verify_people([mislabelled], pages, [], "vapi") == []
    assert explain_rejections([mislabelled], pages, "vapi") == [
        "Jason Mit: quoted in a testimonial, not company staff"]


def test_own_leader_signing_a_quote_is_kept() -> None:
    pages = {ABOUT: '"We built this for developers."\nJane Doe, CEO of Acme'}
    assert len(verify_people([person("Jane Doe")], pages, [], "acme")) == 1
