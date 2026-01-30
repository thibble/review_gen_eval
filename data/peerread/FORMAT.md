# PeerRead Dataset Format Documentation

## Overview

PeerRead is a dataset of scientific peer reviews containing over 14K paper drafts with accept/reject decisions from top-tier venues (ACL, NIPS, ICLR) and over 10K textual peer reviews.

## Dataset Structure

```
data/
├── acl_2017/              # ACL 2017 submissions with reviews
├── conll_2016/            # CoNLL 2016 submissions with reviews
├── iclr_2017/             # ICLR 2017 submissions with reviews
├── arxiv.cs.ai_2007-2017/ # arXiv CS.AI papers (no peer reviews)
├── arxiv.cs.cl_2007-2017/ # arXiv CS.CL papers (no peer reviews)
├── arxiv.cs.lg_2007-2017/ # arXiv CS.LG papers (no peer reviews)
└── nips_2013-2017/        # NIPS papers (must be downloaded separately)
```

Each venue folder contains `train/`, `dev/`, `test/` splits with:
- `reviews/` - JSON files with paper metadata (and reviews when available). **Note:** For arXiv papers, these files exist but contain an empty `reviews: []` array
- `parsed_pdfs/` - Science-parse output (extracted text, sections, references)
- `pdfs/` - Original PDF files (when available)
- `reviews_raw/` - Raw review data (ICLR only)

## File Formats

### 1. Review Files (`reviews/*.json`)

Main data file containing paper metadata and reviews.

#### For Conference Papers (ACL, CoNLL, ICLR)

```json
{
  "id": "304",
  "title": "Paper Title",
  "abstract": "Paper abstract text...",
  "authors": "Author1, Author2, Author3",
  "conference": "ICLR 2017 conference submission",
  "accepted": true,
  "histories": [],
  "reviews": [
    {
      "comments": "Review text with strengths, weaknesses...",
      "RECOMMENDATION": 8,
      "REVIEWER_CONFIDENCE": 4,
      "ORIGINALITY": 4,
      "CLARITY": 3,
      "SOUNDNESS_CORRECTNESS": 2,
      "MEANINGFUL_COMPARISON": 2,
      "SUBSTANCE": 4,
      "IMPACT": 3,
      "APPROPRIATENESS": 5,
      "PRESENTATION_FORMAT": "Poster",
      "IS_META_REVIEW": false,
      "is_meta_review": false,
      "IS_ANNOTATED": true,
      "TITLE": "Review Title",
      "DATE": "16 Dec 2016",
      "OTHER_KEYS": "ICLR 2017 conference AnonReviewer1"
    }
  ]
}
```

#### For arXiv Papers (metadata only, no peer reviews)

```json
{
  "id": "0804.2155",
  "title": "Paper Title",
  "abstract": "Paper abstract...",
  "authors": ["author name"],
  "conference": "AAAI",
  "accepted": true,
  "VERSION": "v1",
  "DATE_OF_SUBMISSION": "14-Apr-2008",
  "SUBJECTS": "cs.CR cs.AI cs.LO",
  "histories": [["v1", "Mon, 14 Apr 2008 12:06:04 GMT  (34kb)", "http://arxiv.org/abs/0804.2155v1", null]],
  "reviews": []
}
```

### 2. Parsed PDF Files (`parsed_pdfs/*.pdf.json`)

Science-parse output with extracted paper structure:

```json
{
  "name": "paper.pdf",
  "metadata": {
    "source": "CRF",
    "title": "Extracted Paper Title",
    "authors": ["Author1", "Author2"],
    "emails": ["author@email.com"],
    "sections": [
      {
        "heading": "1 Introduction",
        "text": "Section text content..."
      },
      {
        "heading": "2 Method",
        "text": "Method description..."
      }
    ],
    "references": [
      {
        "title": "Referenced Paper Title",
        "author": ["Author Name"],
        "venue": "Conference/Journal",
        "year": 2020,
        "citeRegEx": "Author.,? 2020",
        "shortCiteRegEx": "Author."
      }
    ]
  }
}
```

## Field Reference

### Paper Metadata Fields

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Paper identifier |
| `title` | string | Paper title |
| `abstract` | string | Paper abstract |
| `authors` | string/list | Author names |
| `conference` | string | Venue/conference name |
| `accepted` | boolean | Accept/reject decision |
| `SCORE` | int | Overall paper score (when available) |
| `histories` | list | Version history (arXiv only) |
| `VERSION` | string | Paper version (arXiv only) |
| `DATE_OF_SUBMISSION` | string | Submission date |
| `SUBJECTS` | string | arXiv subject categories |

### Review Fields

| Field | Type | Scale | Description |
|-------|------|-------|-------------|
| `comments` | string | - | Full review text |
| `RECOMMENDATION` | int | 1-10 | Overall recommendation score |
| `REVIEWER_CONFIDENCE` | int | 1-5 | Reviewer's expertise level |
| `ORIGINALITY` | int | 1-5 | Novelty rating |
| `CLARITY` | int | 1-5 | Writing clarity |
| `SOUNDNESS_CORRECTNESS` | int | 1-5 | Technical correctness |
| `MEANINGFUL_COMPARISON` | int | 1-5 | Comparison with prior work |
| `SUBSTANCE` | int | 1-5 | Depth of contribution |
| `IMPACT` | int | 1-5 | Potential impact |
| `APPROPRIATENESS` | int | 1-5 | Fit for venue |
| `PRESENTATION_FORMAT` | string | - | "Poster" or "Oral Presentation" |
| `IS_META_REVIEW` | bool | - | Whether this is a meta-review |
| `IS_ANNOTATED` | bool | - | Whether review has aspect annotations |
| `TITLE` | string | - | Review title/summary |
| `DATE` | string | - | Review submission date |
| `OTHER_KEYS` | string | - | Reviewer identifier |

## Venue-Specific Notes

### ICLR 2017
- Contains `reviews_raw/` folder with unprocessed reviews
- Reviews include discussion threads and author responses
- Rich multi-turn review data

### ACL 2017
- Includes original PDFs
- Aspect-annotated reviews
- Presentation format recommendations

### arXiv
- Files in `reviews/` folder contain paper metadata but with empty `reviews: []` array (no actual peer reviews)
- The `conference` field indicates where the paper was published (e.g., "AAAI")
- `accepted: true` means the paper was published at the listed venue
- Used for accept/reject prediction from abstract only
- Contains version history

### NIPS 2013-2017
- Must be downloaded separately (licensing)
- Run crawler script: `python code/data_prepare/crawler/NIPS_crawl.py $year $output_dir`

## Statistics

| Dataset | Train | Dev | Test | Total |
|---------|-------|-----|------|-------|
| ACL 2017 | 123 | 7 | 7 | 137 |
| CoNLL 2016 | 19 | 1 | 2 | 22 |
| ICLR 2017 | 349 | 40 | 38 | 427 |
| arXiv CS.AI | 3682 | 205 | 205 | 4092 |
| arXiv CS.CL | 2374 | 132 | 132 | 2638 |
| arXiv CS.LG | 4543 | 252 | 253 | 5048 |

## Usage Example (Python)

```python
import json

# Load a review file
with open('data/iclr_2017/train/reviews/304.json') as f:
    paper = json.load(f)

print(f"Title: {paper['title']}")
print(f"Accepted: {paper['accepted']}")
print(f"Number of reviews: {len(paper['reviews'])}")

for i, review in enumerate(paper['reviews']):
    if not review.get('IS_META_REVIEW'):
        print(f"\nReview {i+1}:")
        print(f"  Score: {review.get('RECOMMENDATION')}")
        print(f"  Confidence: {review.get('REVIEWER_CONFIDENCE')}")
```

## Citation

```bibtex
@inproceedings{kang18naacl,
  title = {A Dataset of Peer Reviews (PeerRead): Collection, Insights and NLP Applications},
  author = {Dongyeop Kang and Waleed Ammar and Bhavana Dalvi and Madeleine van Zuylen 
            and Sebastian Kohlmeier and Eduard Hovy and Roy Schwartz},
  booktitle = {NAACL},
  year = {2018}
}
```

