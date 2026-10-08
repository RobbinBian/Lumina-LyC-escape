# GitHub Research Code Upload Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish the current analysis, plotting, HPC, catalog, and IC preparation code to RobbinBian/Lumina-LyC-escape.

**Architecture:** Copy current source files into a separate clean repository with original relative paths and a checksum manifest. Preserve the working LyC directory and its data-heavy local Git history.

**Tech Stack:** Python, Git, GitHub CLI, existing Slurm workflows.

## Global Constraints

- Destination: `https://github.com/RobbinBian/Lumina-LyC-escape`.
- Preserve original scripts, manuscript, data, and Git history.
- Include analysis, plotting, HPC, catalog, and IC preparation sources and small required reference inputs.
- Exclude credentials, agent state, large data products, logs, and generated caches.
- Do not execute research jobs during packaging.

---

### Task 1: Export

- [x] Inspect current sources and local Git history.
- [x] Select a separate clean checkout at `/home/yuanbian/project/Lumina-LyC-escape`.
- [x] Copy the source inventory and related legacy scripts; preserve relative paths.
- [x] Include templates, reference tables, and workflow documentation.
- [x] Clear only exported notebook outputs and record source/export checksums.

### Task 2: Document and validate

- [x] Write README, dependency lists, data/path documentation, and Git exclusions.
- [x] Validate file coverage, checksums, Python/shell syntax, notebook JSON, sizes, and credential patterns.
- [x] Record pre-existing limitations without altering the scientific scripts.

### Task 3: Publish

- [x] Initialize main, configure origin, and commit reviewed files.
- [x] Authenticate with GitHub and inspect remote refs.
- [ ] Push without force and verify matching local/remote commits.

The initial push was rejected by GitHub email privacy protection. This new repository uses the authenticated account's GitHub noreply address; the rejected local commit was amended before publication.
