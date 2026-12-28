# Labelled companies

Not created yet. The scores are only meaningful if a person labels these.

1. Pick 12 software companies, not postman.com, supabase.com or vapi.ai.
   Include some with investor lists, testimonials and no team page.
2. Save their pages: `python -m enricher.evals save linear.app render.com ...`
3. Read each saved site and write `gold/labels.json`, 8 `practice` and 4 `hidden`:

```json
[
  {
    "domain": "example.com",
    "split": "practice",
    "emails": ["hello@example.com"],
    "people": [{"name": "Jane Doe", "role": "CEO", "linkedin_url": null}]
  }
]
```

List only company leaders that appear on the saved pages. Use `null` for a role
or link the pages do not show.
