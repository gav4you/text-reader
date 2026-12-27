# Claude Code handoff: sponsor-triage privacy review

## Assignment

Independently review the existing sponsorship privacy fix for gav4you/text-reader, on `fix/sponsor-triage-privacy` ([PR #19](https://github.com/gav4you/text-reader/pull/19)). The patch has been prepared and mock-tested; it is not deployed. Verify the current branch and review the actual diff, not just this handoff. Resolve any confirmed defects with small, reviewable changes on this branch, then retest and report back. Do not merge or push to main; stop for Gavriel's approval before any merge, deployment, or production workflow run.

## Linked review branches

| Repository | Branch | PR | Last mock-tested code commit |
| --- | --- | --- | --- |
| gav4you/text-reader | fix/sponsor-triage-privacy | [#19](https://github.com/gav4you/text-reader/pull/19) | `8b04c7474700` |
| gav4you/go-tailwind | fix/sponsor-triage-privacy | [#247](https://github.com/gav4you/go-tailwind/pull/247) | `50e2b191f5b0` |
| gav4you/Golang-Development-Project | fix/sponsor-triage-privacy | [#7](https://github.com/gav4you/Golang-Development-Project/pull/7) | `45ca96ede845` |

The same workflow existed in all three repositories. Review consistency across the three fixes without copying unrelated files or changing their existing releases. The repository names and heads above were verified December 27, 2026; recheck before acting because the branches may advance.

## Why the patch exists

The original sponsor-triage workflow could expose private sponsorship metadata in public logging or optional Discord alerts. A private-only sponsorship should be indistinguishable from no eligible public sponsorship. No disclosure is established. Don't inspect, use, or log real sponsorship data to verify this.

## Review order

1. Check repository, branch, working tree, remotes, current PR head and base. Do not discard or overwrite existing work. Review `git diff origin/main...HEAD` (refresh the actual base remotely if appropriate). If the branch has diverged, identify the difference; do not rebase or force-push without approval.
2. Read the full `.github/workflows/sponsor-triage.yml`, including triggers, permissions, query, pagination, filtering, organization lookups, label thresholds, logging, and optional webhook. Inspect all paths that might reveal sponsor information, including failures, dry runs, and unexpected response values.
3. Enforce the privacy and behavior acceptance criteria below. If a safe check fails, make the narrowest fix, add a durable regression fixture, and rerun it on the branch.
4. Review the workflow syntax and the mocked test entry point. Run available relevant repository checks without using real credentials, reaching external sponsorship endpoints, starting a live Actions run, or sending webhook requests. Use synthetic inputs only.
5. Verify final diff, branch, and exact tested commit. Keep changes on the existing review branch/PR; do not merge, publish, alter secrets, or change GitHub Sponsors settings.

## Required acceptance criteria

- The request uses `includePrivate: false`. Unexpected records are rejected unless `privacyLevel === 'PUBLIC'`, before membership lookups, tier selection, logs, labels, or webhooks. One-time and malformed pledges are excluded.
- Private-only and absent public sponsorship must produce identical outward output, including log content and side effects, in issue-event and dry-run modes. Do not emit even a generic message that reveals a private match. Never echo raw GraphQL or membership error bodies.
- When both private and public records exist, only public records may influence labels, tier selection, organization association, logs, or notification. A qualifying public recurring pledge or public organization membership still receives the correct priority; no label below the threshold. A dry run has no label or webhook side effects.
- Existing public behavior, sponsor button, sponsor wall and unrelated workflow files remain intact. Check documentation/comments for conflicting privacy claims. Review whether inputs or failure paths can bypass the filter.
- Test fictional private person, private organization, no matches, public person, public organization member/nonmember, mixed privacy with a higher private tier, one-time and unknown privacy data, dry run, missing token, and GraphQL/membership failure. For every private-only/no-public case assert equivalent log output, no label API calls, no webhook calls, and no private organization membership lookup. Test public tiers around $25/$500/$1,000. Use mocked data only.

## Existing test evidence and rerun

11 fictional scenarios previously passed against the exact workflow script using mocked GitHub and webhook interfaces. The harness was not committed in this repo. For repeatable regression testing, inspect the shared harness at [go-tailwind PR #247](https://github.com/gav4you/go-tailwind/blob/fix/sponsor-triage-privacy/tools/sponsor-triage/privacy.test.mjs), adapt locally to this workflow, verify its assumptions and commit an equivalent test on this branch if it adds value. Run it directly with Node and report its result.

Use the actual embedded JavaScript for the regression harness, not a separately rewritten approximation. A green mock suite is not production verification. Do not run the `sponsor-triage` workflow with real secrets or use a live sponsor login to exercise the code.

## Report to Gavriel

Provide findings in severity order, citing file/line and reproducer, or explicitly say no findings after review. Include tested commit, commands, pass/fail/skip counts, changes made, outstanding risks, and merge recommendation. Explain any unverified behavior or limitation. Keep main untouched and leave the PR open for owner approval.

Start: read this handoff, confirm the current repository and branch, and begin the independent review. 
