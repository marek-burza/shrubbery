# Implementation Plan Format

Save to `numerai/advisor_plan.md` using this structure. This plan is written for a Claude Code agent to execute.

```markdown
# Numerai Pipeline Improvement Plan

_Generated: [date]_
_Companion to: advisor_ideas.md_

## Overview

[1 paragraph summary: what this plan achieves, expected impact on tournament performance, total scope]

## Prerequisites

- [Any setup steps, dependencies, or access needed before starting]
- [Reference to shrubbery CLAUDE.md for code style and build commands]

## Phase 1: Quick Wins

Target: Implement in a single session. Low risk, immediate value.

### Task 1.1: [Title matching QW-N from ideas doc]

**Idea reference**: QW-N from advisor_ideas.md

**Files to modify**:
- `shrubbery/[file].py` — [what to change]
- `numerai/[model].py` — [what to change]

**Implementation steps**:
1. [Specific code change — what to add/modify/remove]
2. [Next step]
3. [...]

**Validation**:
- [ ] Lint passes: `ruff check --select I src && ruff format --check` (in shrubbery)
- [ ] [Describe how to verify the change works — e.g. "model trains without errors"]
- [ ] [Describe expected outcome — e.g. "W&B run shows improved Sharpe"]

**Rollback**: [How to undo if it causes problems]

[repeat for each quick win task]

## Phase 2: High-Impact Changes

Target: Implement one at a time. Test each before proceeding.

### Task 2.1: [Title matching HI-N from ideas doc]

**Idea reference**: HI-N from advisor_ideas.md

**Files to create**:
- `shrubbery/[new_file].py` — [purpose]

**Files to modify**:
- `shrubbery/[file].py` — [what to change]
- `numerai/[model].py` — [what to change]

**Implementation steps**:
1. [Detailed step with code snippets where helpful]
2. [Step]
3. [...]

**New dependencies** (add to `pyproject.toml` if needed):
- `package-name>=version` — [why needed]

**Integration points**:
- [How this connects to existing pipeline components]
- [Which scikit-learn interfaces to implement]

**Validation**:
- [ ] Lint passes
- [ ] New component follows scikit-learn BaseEstimator interface
- [ ] [Specific validation step]

**Rollback**: [How to undo]

[repeat for each high-impact task]

## Phase 3: Strategic Bets

Target: Implement as isolated experiments. Run alongside existing models.

### Task 3.1: [Title matching SB-N from ideas doc]

**Idea reference**: SB-N from advisor_ideas.md

**Approach**: [High-level approach — create a new model variant file vs. modify shrubbery core]

**Implementation steps**:
1. [Step]
2. [...]

**Experiment design**:
- Create new model variant file `numerai/[name].py`
- Run alongside existing models for [N] weeks
- Compare W&B metrics: [which metrics to compare]
- Success criteria: [concrete threshold — e.g. "Sharpe > 0.5 on validation"]

**Validation**:
- [ ] [Validation steps]

**Rollback**: Delete the model variant file — no impact on existing models.

[repeat for each strategic bet task]

## Execution Notes for AI Agent

- Run `ruff format` and `ruff check --select I --fix src` after every change to shrubbery
- All new model classes must implement `fit(X, y)` and `predict(X)` following scikit-learn conventions
- The era column is always index 0 in the feature array (if present - pipelines may remove it) — respect this in all new components
- Use single quotes, 79-char line length, 4-space indentation in shrubbery code
- New model variant files in the numerai repo should be copied from an existing file (e.g. `again.py`) and modified
- After implementing each phase, update `numerai/CLAUDE.md` if the architecture, model variant table, or shared defaults have changed
- After implementing each phase, update `numerai/README.md` by removing ideas that have been implemented and adding any new research leads discovered during implementation
- After implementing each phase, update `numerai/.claude/skills/data-scientist-advisor/RESEARCH_DOMAINS.md` to reflect the new pipeline state: update "Current:" lines, remove adopted/rejected techniques, add new directions discovered
```

## Writing guidelines

- Every task must trace back to a specific idea in `numerai/advisor_ideas.md`
- Steps must be specific enough that an agent can execute them without guessing (file paths, function signatures, class names)
- Include code snippets for non-obvious implementations (new class skeletons, integration points)
- Validation steps must be concrete and checkable — no vague "verify it works"
- Phase ordering matters: quick wins first (build momentum), then high-impact (core improvements), then strategic bets (experiments)
- Within each phase, order tasks so dependencies are resolved first
