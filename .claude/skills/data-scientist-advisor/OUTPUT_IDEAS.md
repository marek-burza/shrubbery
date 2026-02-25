# Ideas Document Format

Save to `numerai/advisor_ideas.md` using this structure.

```markdown
# Numerai Pipeline Improvement Ideas

_Generated: [date]_
_Based on: current pipeline state, README research notebook, recent ML advancements_

## Summary

[2-3 sentence overview of top findings and recommended direction]

## Quick Wins (< 1 day each, low risk)

### QW-1: [Title]
- **What**: [1-2 sentences describing the change]
- **Why**: [Expected impact on Sharpe/MMC/correlation, with reasoning]
- **Where**: [Which files in shrubbery/numerai to modify]
- **Evidence**: [Link to paper, forum post, or benchmark supporting this]

[repeat for each quick win]

## High-Impact Changes (1-5 days each, medium risk)

### HI-1: [Title]
- **What**: [Description of the change]
- **Why**: [Expected impact with reasoning]
- **Where**: [Files to modify and new files to create]
- **Trade-offs**: [What could go wrong, what you might lose]
- **Evidence**: [Supporting links]
- **Dependencies**: [Other ideas this depends on or enables]

[repeat for each high-impact change]

## Strategic Bets (1-2 weeks each, higher risk, potentially transformative)

### SB-1: [Title]
- **What**: [Description]
- **Why**: [Potential impact if successful]
- **Where**: [Scope of changes]
- **Trade-offs**: [Risks and mitigation]
- **Evidence**: [Supporting links]
- **Validation approach**: [How to test if this works before full commitment]

[repeat for each strategic bet]

## Ideas Considered but Not Recommended

### NR-1: [Title]
- **Why not**: [Reason — already tried, doesn't fit pipeline, insufficient evidence, etc.]

## Research Sources

- [Bulleted list of key sources consulted with URLs]
```

## Writing guidelines

- Target audience: software engineer with ML experience but not deep ML research background
- Each idea must specify concrete changes (not vague "explore X" suggestions)
- Include specific hyperparameter suggestions, library names, and architecture details where possible
- Rank within each group by impact/effort ratio (best first)
- Reference current pipeline components by their actual names (e.g. `Ensembler`, `GenericEmbedder`, `NumeraiBestGridSearchEstimator`)
- If an idea builds on something from the README research notebook, acknowledge it
- Aim for 5-8 quick wins, 5-10 high-impact changes, and 3-5 strategic bets
