# Domain Docs

How the engineering skills should consume this repo's domain documentation when exploring the codebase.

## Before exploring, read these

- **`docs/bible/README.md`** — the game bible's index. Its Glossary section is this repo's domain vocabulary, and its file table points at the bible file for each area.
- **`CONTEXT.md`** at the repo root, if it exists. It holds engine and code terms that the bible's glossary does not.
- **`docs/adr/`** — read the decision records that touch the area you're about to work in.

If `CONTEXT.md` or `docs/adr/` don't exist yet, **proceed silently**. Don't flag their absence; don't suggest creating them upfront. The `/domain-modeling` skill (reached via `/grill-with-docs` and `/improve-codebase-architecture`) creates them lazily when terms or decisions actually get resolved.

## File structure

Single-context repo:

```
/
├── CONTEXT.md            ← engine and code terms, created when needed
├── docs/bible/           ← the game design; README.md holds the glossary
├── docs/adr/             ← decision records
├── engine/               ← Tatara
└── game/                 ← Horimono's own code
```

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as defined in the bible's glossary or in `CONTEXT.md`. Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in either yet, that's a signal — either you're inventing language the project doesn't use (reconsider) or there's a real gap (note it for `/domain-modeling`).

## Settled and Draft

Each bible section is marked Settled or Draft. A Settled section is the owner's decision and changes only on his word. A Draft section can be revised. If your output contradicts a Settled section, surface it explicitly rather than silently overriding it.

## Flag ADR conflicts

If your output contradicts an existing ADR, surface it explicitly rather than silently overriding:

> _Contradicts ADR-0007 (render graph) — but worth reopening because…_
