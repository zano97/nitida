"""Papers: how the catalogues are asked and read, and the reference list the program brings along."""
import asyncio
import gzip
import json
import re
import time
from types import SimpleNamespace

import httpx
import pytest

from ai import bands, glossary, literature, references
from ai.materials import asked
from ai.references import Reference


def words_of(text):
    index = {}
    for place, word in enumerate(text.split()):
        index.setdefault(word, []).append(place)
    return index


OPENALEX = {"results": [{
    "id": "https://openalex.org/W1", "doi": "https://doi.org/10.1000/one", "display_name": "Phonons of <i>MoS<sub>2</sub></i>",
    "publication_year": 2012, "cited_by_count": 90,
    "authorships": [{"author": {"display_name": "Ann Lee"}}, {"author": {"display_name": "Ingrid De Wolf"}},
                    {"author": {"display_name": "Laurens van der Maaten"}}],
    "primary_location": {"source": {"display_name": "Physical Review B"}},
    "biblio": {"volume": "85", "issue": "16", "first_page": "161403", "last_page": "161403"},
    "abstract_inverted_index": words_of("We study flakes. The E 2g and A 1g modes are at 384.5 and 409 cm −1 . Nothing else is seen."),
}, {"id": "https://openalex.org/W2", "display_name": None}]}

EUROPE_PMC = {"resultList": {"result": [{
    "title": "Raman of anatase &amp; rutile.", "abstractText": "<h4>Methods</h4>We grew films.<h4>Results</h4>The E<sub>g</sub> mode is at 144 cm<sup>-1</sup>.",
    "authorList": {"author": [{"lastName": "Ruiz", "firstName": "Ana"}, {"lastName": "Li", "initials": "B"}, {"collectiveName": "A group"}]},
    "pubYear": "2021", "citedByCount": 3, "doi": "10.1000/two", "source": "MED", "id": "123", "pageInfo": "11-19",
    "journalInfo": {"volume": "7", "issue": "2", "journal": {"title": "Materials"}},
}]}}


def test_a_paper_of_openalex(web):
    web.replies = {"openalex": OPENALEX}
    (paper,), catalogue = asyncio.run(literature.search("MoS2 AND Raman"))      # the one without a title is left out
    assert paper.reference == Reference("Lee, Ann; De Wolf, Ingrid; van der Maaten, Laurens", "Phonons of MoS2",
                                        "Physical Review B", 2012, "85", "16", "161403", "10.1000/one", "https://openalex.org/W1")
    assert paper.url == "https://doi.org/10.1000/one" and paper.citations == 90 and catalogue == "OpenAlex"
    assert paper.sentences == ("We study flakes.", "The E2g and A1g modes are at 384.5 and 409 cm-1.", "Nothing else is seen.")


ODD = {"no JSON": b"<html>busy</html>", "other JSON": {"error": "other JSON"}, "nothing in it": {"results": [None], "resultList": {"result": [None]}},
       "a list": [1, 2], "deep": b"[" * 100_000, "too large": b" " * (literature.LARGEST + 1)}


@pytest.mark.parametrize("problem", [httpx.ConnectError("no network"), 429, 503, *ODD.values()], ids=["offline", "429", "503", *ODD])
def test_the_second_catalogue_answers_when_the_first_does_not(web, problem):
    web.replies = {"openalex": problem, "europepmc": EUROPE_PMC}
    (paper,), catalogue = asyncio.run(literature.search("TiO2 AND Raman"))
    assert paper.reference == Reference("Ruiz, Ana; Li, B", "Raman of anatase & rutile", "Materials", 2021, "7", "2", "11-19",
                                        "10.1000/two", "https://europepmc.org/article/MED/123")
    assert paper.sentences == ("We grew films.", "The Eg mode is at 144 cm-1.") and catalogue == "Europe PMC"
    assert web.asked[1].url.params["query"] == "TITLE_ABS:(TiO2 AND Raman)"


def test_an_odd_record_costs_one_paper(web):
    odd = [None, 5, {"display_name": ["a list"], "abstract_inverted_index": 5}, {"display_name": "x", "authorships": [None]}]
    web.replies = {"openalex": {"results": [*odd, *OPENALEX["results"]]}}
    assert [paper.title for paper in asyncio.run(literature.search("MoS2")).papers] == ["Phonons of MoS2"]


def test_an_answer_that_is_packed_twice_is_not_opened(web):
    """A thousand times larger each time: 4 MB could become more than a computer has."""
    twice = gzip.compress(gzip.compress(json.dumps(OPENALEX).encode()))
    web.replies = {"openalex": lambda _: httpx.Response(200, headers={"Content-Encoding": "gzip, gzip"}, content=twice), "europepmc": EUROPE_PMC}
    assert asyncio.run(literature.search("MoS2")).catalogue == "Europe PMC"
    web.replies["openalex"] = lambda _: httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=gzip.compress(json.dumps(OPENALEX).encode()))
    assert asyncio.run(literature.search("MoS2")).catalogue == "OpenAlex"


def test_half_a_character_is_left_out(web):
    """JSON can carry the half of an emoji. No file can hold it."""
    broken = json.dumps({"results": [{**OPENALEX["results"][0], "display_name": "Phonons \ud83d of MoS2"}]}).encode()
    web.replies = {"openalex": broken}
    (paper,), _ = asyncio.run(literature.search("MoS2"))
    assert paper.title.encode() and paper.title.replace("?", "").split() == ["Phonons", "of", "MoS2"]


@pytest.mark.parametrize("name, written", [
    ("Ann Lee", "Lee, Ann"), ("Laurens van der Maaten", "van der Maaten, Laurens"), ("Robert Smith Jr.", "Smith Jr., Robert"), ("Lee, Ann", "Lee, Ann"),
    ("The ATLAS Collaboration", "The ATLAS Collaboration"), ("Plato", "Plato"), ("", "")])
def test_the_family_name_comes_first(name, written):
    assert literature._family_first(name) == written


@pytest.mark.parametrize("name, written", [
    ("Advanced science (Weinheim, Baden-Wurttemberg, Germany)", "Advanced Science"), ("Langmuir : the ACS journal of surfaces and colloids", "Langmuir"),
    ("Dalton transactions (Cambridge, England : 2003)", "Dalton Transactions"), ("Guang pu xue yu guang pu fen xi = Guang pu", "Guang Pu Xue Yu Guang Pu Fen Xi"),
    ("The journal of physical chemistry. C, Nanomaterials and interfaces", "The Journal of Physical Chemistry C"), ("Journal of chromatography. A", "Journal of Chromatography A"),
    ("Spectrochimica acta. Part A, Molecular and biomolecular spectroscopy", "Spectrochimica Acta Part A"), ("ACS nano", "ACS Nano"), ("iScience", "iScience"), ("", ""),
    ("Journal of physics. Condensed matter : an Institute of Physics journal", "Journal of Physics: Condensed Matter"), ("Food Research International.", "Food Research International"),
    ("npj 2D materials and applications", "npj 2D Materials and Applications"), ("Angewandte Chemie (International ed. in English)", "Angewandte Chemie International Edition")])
def test_a_journal_is_written_as_in_a_bibliography(name, written):
    assert literature._journal(name) == written


def test_a_preprint_has_an_archive_and_no_journal(web):
    preprint = {"title": "Hydronium (H 3 O) in films", "pubYear": "2025", "source": "PPR", "id": "PPR1",
                "bookOrReportDetails": {"publisher": "Authorea Preprints", "yearOfPublication": 2025}}
    web.replies = {"europepmc": {"resultList": {"result": [preprint, {**preprint, "title": "Another one", "bookOrReportDetails": {}}]}}}
    first, second = asyncio.run(literature.search("WO3 AND Raman")).papers
    assert (first.title, first.reference.journal, second.reference.journal) == ("Hydronium (H3O) in films", "Authorea Preprints", "")


def test_a_preprint_and_its_paper_are_listed_once(web):
    """The paper, where the first of the two was. Another work of the same people stays."""
    work = lambda title, **more: {"title": title, "pubYear": "2023", "authorList": {"author": [{"lastName": "Yang", "firstName": "Li"}]}, **more}
    preprint = work("Large area MoS 2 films", doi="10.21203/rs.1", bookOrReportDetails={"publisher": "Research Square"})
    paper = work("Large Area MoS2 Films.", doi="10.1038/s1", journalInfo={"volume": "13", "journal": {"title": "Scientific Reports"}})
    for works in ([preprint, work("Small area MoS2 films"), paper], [paper, work("Small area MoS2 films"), preprint, {**paper, "doi": None}]):
        web.replies = {"europepmc": {"resultList": {"result": works}}}
        first, second = asyncio.run(literature.search("MoS2")).papers
        assert (first.reference.journal, first.reference.doi, second.title) == ("Scientific Reports", "10.1038/s1", "Small area MoS2 films")


@pytest.mark.parametrize("answer, reason", [(httpx.ConnectError("no network"), "Check the internet connection"), (500, "out of order or busy at the moment. Try")]
                         + [(answer, "sent an answer that the program cannot read") for answer in ODD.values()], ids=["offline", "out of order", *ODD])
def test_without_an_answer_the_reason_is_said(web, answer, reason):
    web.replies = {"": answer}
    with pytest.raises(literature.LiteratureUnavailable, match=reason):
        asyncio.run(literature.search("MoS2"))
    with pytest.raises(literature.LiteratureUnavailable, match="did not answer"):
        asyncio.run(literature.open_articles("MoS2"))


OPEN = {"resultList": {"result": [
    {"pmcid": "PMC1", "citedByCount": 4, "title": "MoS&lt;sub&gt;2&lt;/sub&gt; films"}, {"pmcid": "PMC2", "pubType": "retracted publication; journal article"},
    {"id": "3"}, {"pmcid": "PMC/../4"}, {"pmcid": "PMC5"}]}}


def test_the_articles_that_can_be_read_in_full(web):
    """With a free licence, not retracted, and kept in PubMed Central."""
    web.replies = {"europepmc": OPEN}
    assert asyncio.run(literature.open_articles('WO3 AND "807 cm"')) == [("PMC1", 4, "MoS2 films"), ("PMC5", 0, "")]
    assert web.asked[0].url.params["query"] == 'WO3 AND "807 cm" AND OPEN_ACCESS:Y AND LICENSE:"cc by"'


def test_only_the_search_words_leave_the_computer(web):
    web.replies = {"openalex": 503, "europepmc": OPEN, "amazonaws": b"<article/>"}

    async def everything():
        await literature.search("MoS2 AND Raman")
        await literature.open_articles("MoS2 AND Raman")
        await literature.article_xml("PMC1")
    asyncio.run(everything())
    assert [(request.url.host, set(request.url.params)) for request in web.asked] == [
        ("api.openalex.org", {"search.title_and_abstract", "filter", "per_page", "select"}),
        ("www.ebi.ac.uk", {"query", "resultType", "format", "pageSize"}), ("www.ebi.ac.uk", {"query", "resultType", "format", "pageSize"}),
        ("pmc-oa-opendata.s3.amazonaws.com", set())]
    for request in web.asked:
        assert request.url.scheme == "https" and request.method == "GET" and not request.content
        assert set(request.headers) == {"host", "accept", "accept-encoding", "connection", "user-agent"}
        assert re.fullmatch(r"Nitida/2( \(mailto:support\.nitida@gmail\.com\))?", request.headers["user-agent"])


@pytest.mark.parametrize("replies, xml, versions", [
    ({".1.xml": b"<one/>"}, b"<one/>", 1), ({".1.xml": 404, ".2.xml": b"<two/>"}, b"<two/>", 2), ({"": 404}, None, 3),
    ({".1.xml": b" " * (literature.LARGEST + 1)}, None, 1)])
def test_an_article(web, replies, xml, versions):
    web.replies = replies
    assert asyncio.run(literature.article_xml("PMC12")) == xml
    assert [request.url.path for request in web.asked] == [f"/PMC12.{n}/PMC12.{n}.xml" for n in range(1, versions + 1)]


def test_an_article_that_did_not_arrive_can_be_asked_for_again(web):
    web.replies = {"amazonaws": 503}
    with pytest.raises(httpx.HTTPError):
        asyncio.run(literature.article_xml("PMC12"))


@pytest.fixture()
def clock(web, monkeypatch):
    """A time that goes on only while somebody waits, and the real pauses."""
    now = SimpleNamespace(seconds=1000.0)

    async def sleep(seconds):
        until = now.seconds + seconds
        await asyncio.sleep(0.001)
        now.seconds = max(now.seconds, until)
    monkeypatch.setattr(literature, "PAUSE", web.pauses)
    monkeypatch.setattr(literature, "time", SimpleNamespace(monotonic=lambda: now.seconds))
    monkeypatch.setattr(literature, "asyncio", SimpleNamespace(sleep=sleep, timeout=asyncio.timeout))
    return now


def test_every_service_is_asked_at_its_own_pace(web, clock):
    asked_at = []
    reply = lambda answer: lambda _: asked_at.append(clock.seconds - 1000) or answer
    web.replies = {"openalex": reply(OPENALEX), "europepmc": reply(OPEN)}

    async def ask(*questions):
        await asyncio.gather(*questions)
    asyncio.run(ask(*(literature.search("MoS2") for _ in range(9))))            # however many they are
    assert asked_at == [0, 5, 10, 15, 20, 25, 30, 35, 40]
    asked_at.clear()
    asyncio.run(ask(literature.open_articles("MoS2"), literature.open_articles("MoS2")))
    assert asked_at == [40, 50]


def test_who_gives_up_leaves_the_queue(web, clock):
    web.replies = {"europepmc": OPEN}

    async def ask():
        first, *stopped = [asyncio.create_task(literature.open_articles("WO3")) for _ in range(5)]
        await first
        for task in stopped:
            task.cancel()
        await literature.open_articles("MoS2")
    asyncio.run(ask())
    assert clock.seconds == 1010 and len(web.asked) == 2


def test_who_waits_does_not_ask_after_the_search_was_switched_off(web, clock):
    """A fit of many peaks is looked up in several searches: the user unticks the box after the first one."""
    web.replies = {"openalex": OPENALEX, "europepmc": EUROPE_PMC}

    async def ask():
        literature.allow()
        first, *waiting = [asyncio.create_task(literature.search("MoS2")) for _ in range(4)]
        waiting.append(asyncio.create_task(literature.open_articles("MoS2")))
        await first
        literature.switch_off()
        return await asyncio.gather(*waiting, return_exceptions=True)

    async def later():
        literature.allow()
        return await literature.search("MoS2")
    found = asyncio.run(ask())
    assert [type(one) for one in found[:3]] == [literature.SwitchedOff] * 3 and len(web.asked_for("openalex")) == 1
    assert asyncio.run(later()).catalogue == "OpenAlex"


def test_nobody_waits_for_a_service_that_said_no(web, clock):
    """Nor do those that were in the queue already."""
    web.replies = {"openalex": 429, "europepmc": EUROPE_PMC}

    async def ask():
        return await asyncio.gather(*(literature.search("MoS2") for _ in range(3)))
    assert [found.catalogue for found in asyncio.run(ask())] == ["Europe PMC"] * 3
    assert len(web.asked_for("openalex")) == 1 and clock.seconds == 1020


def test_an_answer_that_never_ends_is_no_answer(web, monkeypatch):
    async def drops():
        while True:
            yield b" "
            await asyncio.sleep(0.01)
    monkeypatch.setattr(literature, "LONGEST_ANSWER", 0.05)
    web.replies = {"openalex": lambda _: httpx.Response(200, content=drops()), "europepmc": EUROPE_PMC}
    assert asyncio.run(literature.search("MoS2")).catalogue == "Europe PMC"


@pytest.mark.parametrize("status, headers, seconds", [
    (429, {"Retry-After": "120"}, 120), (429, {"Retry-After": "999999"}, 1800), (429, {}, 60), (403, {}, 1800)])
def test_a_service_that_refuses_is_left_alone(web, status, headers, seconds):
    web.replies = {"openalex": lambda _: httpx.Response(status, headers=headers), "europepmc": EUROPE_PMC}
    for _ in range(2):
        assert asyncio.run(literature.search("MoS2")).catalogue == "Europe PMC"
    assert len(web.asked_for("openalex")) == 1 and len(web.asked_for("europepmc")) == 2
    assert literature._free_at[literature.OPENALEX] - time.monotonic() == pytest.approx(seconds, abs=5)


def test_one_article_that_is_refused_says_nothing_about_the_others(web):
    web.replies = {"PMC1.": 403, "PMC2.": b"<article/>"}
    with pytest.raises(httpx.HTTPError):
        asyncio.run(literature.article_xml("PMC1"))
    assert asyncio.run(literature.article_xml("PMC2")) == b"<article/>"


@pytest.mark.parametrize("material, words, query", [
    ("MoS2", "", '(MoS2 OR "MoS 2") AND Raman'),
    ("MoS2 on SiO2", "", '(MoS2 OR "MoS 2") AND Raman'),                                    # where the sample lies is not searched
    ("MoS2/WS2 on sapphire", "", '((MoS2 OR "MoS 2") OR (WS2 OR "WS 2")) AND Raman'),
    ("monolayer MoS2", "strain", '(MoS2 OR "MoS 2") AND monolayer AND strain AND Raman'),
    ("graphene", "strain Raman", "graphene AND strain AND Raman"),
    ("GaS flakes", "strain", "(GaS AND gallium) AND strain AND Raman"), ("ZnO", "", "ZnO AND Raman"),
    ("", "doping", "doping AND Raman"),
    ("titanium dioxide", "", '("titanium dioxide" OR (TiO2 OR "TiO 2")) AND Raman'),
    ("1,4-dioxane", "", '"1,4-dioxane" AND Raman'), ("Pb(Zr,Ti)O3", "", '"Pb(Zr,Ti)O3" AND Raman'),
    ("LiNi0.5Mn1.5O4", "", '"LiNi0.5Mn1.5O4" AND Raman'),
    ("", "Mo0.5W0.5S2 alloys", '"Mo0.5W0.5S2" AND alloys AND Raman'),
    ('"tin" OR (lead AND NOT', 'a" OR (NOT b', '"tin lead" AND a AND b AND Raman'),         # nothing of the syntax gets through
])
def test_the_query(material, words, query):
    assert literature.query_for(asked(material), words) == query


def test_a_wider_query():
    assert literature.query_for(asked("monolayer MoS2"), "strain", loose=True) == '(MoS2 OR "MoS 2") AND strain AND Raman'


@pytest.mark.parametrize("raw, clean", [
    ("the E<sub>2g</sub> mode at 383 cm<sup>−1</sup>", "the E2g mode at 383 cm-1"),
    ("the $A_{1g}$ peak, 408 cm$^{-1}$", "the A1g peak, 408 cm-1"),
    ("E 2 g 1 and A 1g at 384 cm(-1)", "E2g1 and A1g at 384 cm-1"),
    ("Abstract: Graphene  has a G band .", "Graphene has a G band."),
    ("Raman of Bi 2 Te 3 and WS 2 on MoS 2.", "Raman of Bi2Te3 and WS2 on MoS2."),
    ("In 2 films of SiO 2 nm thick, SiO 2.5 at 2 K", "In 2 films of SiO 2 nm thick, SiO 2.5 at 2 K"),
    ("Below T < 10 K and for x > 0.5 the mode is at 408 cm-1", "Below T < 10 K and for x > 0.5 the mode is at 408 cm-1"),
])
def test_remains_of_the_typesetting(raw, clean):
    assert literature.tidy(raw) == clean


@pytest.mark.parametrize("part", [" ", "\n\t ", "cm ", "cm {", "cm ( - ", "E 2 ", "<sub>", "$A_{1g}$ ", "MoS 2 "])
def test_an_abstract_without_an_end_is_read_in_a_moment(part):
    started = time.perf_counter()
    assert len(literature.tidy("The E2g mode" + part * 100_000 + "is at 383 cm-1.")) <= literature._LONGEST_TEXT
    assert time.perf_counter() - started < 1


@pytest.mark.parametrize("words, positions, told", [
    ("strain", (), "Strain moves the E2g mode."), ("Raman", (384.2,), "The E2g mode is at 383 cm-1."),
    ("", (), "The E2g mode is at 383 cm-1.")])
def test_what_is_quoted_from_an_abstract(words, positions, told):
    paper = literature._paper("MoS2", "It was grown. The E2g mode is at 383 cm-1. Strain moves the E2g mode. We find a shift of 2 cm-1 per percent.",
                              ["Lee, Ann"], "J", 2010, "", "", "", "10.1/x", "", 1)
    assert literature.telling(paper, words, positions, 1) == [told]


# ---------------------------------------------------------------------------
# The papers the program brings along
# ---------------------------------------------------------------------------

OWN = {name: value for name, value in vars(references).items() if isinstance(value, Reference)}


@pytest.mark.parametrize("name", OWN)
def test_a_reference_can_be_cited(name):
    paper = OWN[name]
    assert paper.title and paper.year and 1880 < paper.year <= 2026 and paper.link.startswith("https://")
    assert all("," in author or " " not in author.strip() for author in paper.authors.split(";"))     # family name first
    assert not re.search(r"<|>|&amp;|\s{2}", "".join((paper.authors, paper.title, paper.journal)))


def test_every_paper_is_there_once_and_is_used():
    links = [paper.link.lower() for paper in OWN.values()]
    assert len(set(links)) == len(links)
    used = {source for material in bands.MATERIALS for told in (*material.bands, *material.readings, *material.effects) for source in told.sources}
    used |= {source for term in glossary.TERMS for source in term.sources}
    import inspect
    from ai import reports
    code = inspect.getsource(reports)
    assert [name for name, paper in OWN.items() if paper not in used and not re.search(rf"\b{name}\b", code)] == []


@pytest.mark.parametrize("authors, short", [
    ("Lee, Ann", "Lee 2010"), ("Lee, Ann; De Wolf, Ingrid", "Lee and De Wolf 2010"), ("Lee, Ann; Wu, B; Li, C", "Lee et al. 2010"),
])
def test_the_short_name(authors, short):
    assert Reference(authors, "T", "J", 2010).short == short
