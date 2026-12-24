"""Paper details for the offline samples and PDFs opened on this computer."""
import re
import xml.etree.ElementTree as ET


# QASPER leaves out the byline. Match each sample to its original arXiv record
# The last 2 fields refer to the proceedings, which can appear much later
SAMPLES = {
    "1810.08699": (
        "Tsolak Ghukasyan, Garnik Davtyan, Karen Avetisyan, Ivan Andrianov",
        "19 October 2018", "November 2018 (ISPRAS)",
        "https://doi.org/10.1109/ISPRAS.2018.00015"),
    "1909.00512": (
        "Kawin Ethayarajh", "2 September 2019", "November 2019 (EMNLP-IJCNLP)",
        "https://aclanthology.org/D19-1006/"),
    "1909.11687": (
        "Sanqiang Zhao, Raghav Gupta, Yang Song, Denny Zhou",
        "25 September 2019", "April 2021 (EACL, revised title)",
        "https://aclanthology.org/2021.eacl-main.238/"),
    "1704.06194": (
        "Mo Yu, Wenpeng Yin, Kazi Saidul Hasan, Cicero dos Santos, Bing Xiang, Bowen Zhou",
        "20 April 2017", "July 2017 (ACL)",
        "https://aclanthology.org/P17-1053/"),
    "1912.01214": (
        "Baijun Ji, Zhirui Zhang, Xiangyu Duan, Min Zhang, Boxing Chen, Weihua Luo",
        "3 December 2019", "April 2020 (AAAI)",
        "https://doi.org/10.1609/AAAI.V34I01.5341"),
}


# Keep the source with the value so the reader can check it
def field(value, source, url=None):
    return {"text": " ".join(value.split())[:1000], "section": source, "url": url}


# Use the version matching the QASPER title, including the renamed third paper
def sample_record(key, title):
    if key not in SAMPLES:
        return {"title": field(title, "Document title")}
    authors, submitted, published, url = SAMPLES[key]
    link = f"https://arxiv.org/abs/{key}v1"
    return {
        "title": field(title, "Sample title", link),
        "authors": field(authors, "arXiv byline", link),
        "submitted": field(submitted, "First arXiv submission", link),
        "published": field(published, "Conference proceedings", url),
    }


# Some publishers store the byline and publication date in embedded XMP instead of PDF properties
def xmp_fields(xml):
    if not xml or len(xml) > 1_000_000 or "<!DOCTYPE" in xml.upper():
        return {}
    try:
        root = ET.fromstring(xml)
    except (ET.ParseError, LookupError, ValueError):
        return {}
    dc = "{http://purl.org/dc/elements/1.1/}"
    result = {}
    for name, tag in (("authors", "creator"), ("title", "title")):
        item = root.find(".//" + dc + tag)
        if item is not None:
            parts = [v.strip() for v in item.itertext() if v.strip()]
            if parts:
                result[name] = field(", ".join(parts) if name == "authors" else parts[0], "PDF XMP")
    for item in root.iter():
        for tag, value in [(item.tag, item.text), *item.attrib.items()]:
            if tag.split("}")[-1] in ("publicationDate", "published", "issued") and value and value.strip():
                result["published"] = field(value, "PDF XMP")
    return result


# Read explicit details only. A PDF creation or modification time is not a publication date
def pdf_record(doc, first_page):
    properties = doc.metadata or {}
    try:
        record = xmp_fields(doc.get_xml_metadata())
    except RuntimeError:
        record = {}
    for name, key in (("authors", "author"), ("title", "title")):
        value = (properties.get(key) or "").strip()
        if value.lower() not in ("", "unknown", "anonymous", "untitled", "none"):
            record.setdefault(name, field(value, "PDF properties"))

    # If a field is missing, check labelled lines before the abstract on page 1
    page, text = first_page
    if page == "Page 1":
        for line in text.splitlines()[:18]:
            line = line.strip()
            if re.match(r"^(abstract|introduction)\b", line, re.I):
                break
            for name, label in (
                ("authors", r"authors?\s*[:\-]|by\s+"),
                ("title", r"title\s*[:\-]"),
                ("published", r"published(?: online)?(?: on)?\s*[:\-]?|publication date\s*[:\-]"),
            ):
                match = re.fullmatch(r"(?:" + label + r")\s*(.{2,300})", line, re.I)
                if match and (name != "published" or re.search(r"\b(?:19|20)\d\d\b", match[1])):
                    record.setdefault(name, field(match[1], "Page 1"))
    return record


# Route just the bibliographic questions here. "What did the authors measure?" still needs retrieval
def requested_fields(question):
    q = " ".join(re.findall(r"\w+", question.lower()))
    q = re.sub(r"^(?:please )?(?:(?:can|could) you )?(?:tell me |give me |list |show me )?", "", q)
    q = re.sub(r"\b(?:of |for )?(?:this |the )?(?:research )?(?:paper|article|study|work|document|pdf)(?: s)?\b", "", q)
    q = " ".join(q.split())
    q = re.sub(r"^(?:who|what|which) (?:is|are|was|were) ", "", q)
    q = re.sub(r"\b(?:the|its|this|it|and|in|was|is)\b", " ", q)
    q = " ".join(q.split())
    q = re.sub(r"\b(?:who (?:wrote|authored|has written)|written by whom|by whom written)\b", "authors", q)
    q = re.sub(r"\b(?:when|what year|which year|what date) (?:first )?(?:submitted|posted|published on arxiv)(?: on arxiv)?\b", "submitted", q)
    q = re.sub(r"\b(?:when|what year|which year|what date) (?:first )?(?:published|released)\b", "published", q)
    labels = {"authors": r"authors?(?: s)?(?: names?)?|names? of authors?|byline",
              "title": r"title|name|what titled|what called", "published": r"publication(?: date| year)?|date of publication|year of publication|year|date|published",
              "submitted": r"(?:arxiv )?submission date|submitted"}
    fields = []
    for name, pattern in labels.items():
        q, count = re.subn(r"\b(?:" + pattern + r")\b", " ", q)
        if count:
            fields.append(name)
    return fields if not q.strip() else []


# Cite each field directly. Missing records should never turn into invented names
def lookup(question, record):
    fields = requested_fields(question)
    if not fields:
        return None
    labels = {"title": "Title", "authors": "Authors", "published": "Publication date",
              "submitted": "First submission"}
    lines, hits = [], []
    for name in fields:
        if name in record:
            entry = record[name]
            hits.append(entry)
            lines.append(f"{labels[name]} — {entry['text']} [S{len(hits)}]")
        else:
            lines.append(f"{labels[name]} — unavailable in the document details.")
    return {"metadata": True, "answer": "\n".join(lines), "hits": hits}
