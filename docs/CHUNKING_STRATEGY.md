# Parsing and chunking

| Decision | Choice | Why |
|---|---|---|
| Unit | Section, then a token window (256 tokens, 32 overlap) | A chunk that spans two sections retrieves badly and cites the wrong heading. The size is measured, not guessed: see [EVALUATION.md](EVALUATION.md). all-MiniLM-L6-v2 also ignores everything after 256 word pieces, so the second half of a 512-token chunk is invisible to semantic search |
| Headings | Font over 1.15× the body size, or `Item 1A` / `Appendix` / `Section B` / numbered patterns | Always start a new chunk. Consecutive headings ("Item 1A." + "Risk Factors") are joined |
| Sub-headings | A whole block in bold at body size | Filings mark most structure this way. They start a new chunk only once the current one is half full, otherwise a filing becomes hundreds of fragments |
| Page tracking | `page`, `page_end` and `page_breaks=[[char_offset, page], …]` per chunk | A chunk can span a page break. A verified quote maps to its exact page |
| Headers and footers | Removed only if in the top or bottom 8% of the page **and** repeated on at least 30% of pages (digits normalised), or a bare page number | Position plus frequency avoids deleting body text |
| Tables | pdfplumber → markdown, as their own chunks; long ones split by row with the header repeated | See below |
| Scanned pages | OCR when a page has almost no text, when images cover half of it and the text is thin, or when the text layer is garbled | A printed header over a scan used to hide the whole page. The native text is kept unless OCR clearly read more. One page may take at most 45 seconds |
| Line ends | "retrie-" + "val" → "retrieval" | Otherwise neither keyword search nor quote checking finds the word |
| Embedding text | `{document} \| {section}` + text | "Increased 12%" becomes findable by company and section |

## What real filings taught us about tables

The first version passed its tests on synthetic PDFs and then produced this from a 10-K: `| Net sales | $ | 34,229 |  | $ | 35,355 |`, with no years. Three fixes:

1. **Years.** In filings the column years are printed above the ruled area. Up to four short lines directly above a table are kept with it.
2. **Split cells.** `$`, `%` and `)` sit in their own columns. They are joined to their number and empty columns are dropped.
3. **False tables.** Shaded or boxed prose is detected as a table whose cells cut words in half. A table is rejected if its cells hold less than 90% of the characters in that area, or if it has one column; its text then comes through as normal text.

Known limits: tables without ruled lines stay as text, and equations, footnotes and complex multi-column pages can be out of order.
