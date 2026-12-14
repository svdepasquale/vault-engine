// Consolidation pass over journal-shaped vault pages (vault CLAUDE.md §Consolidate),
// first run 2026-10-06/07 (12 pages in two waves: 6 then 15 agents).
// Per unit: an Opus draft written ONLY to the scratchpad, an independent Sonnet
// verifier (lost / drift / unsupported), an Opus revision that applies or rejects
// each finding. Nothing here writes the vault: the caller applies one unit at a
// time — check the live page's blob still equals the base blob, copy the draft, run
// the gate (same gold files before and after), commit with the ledger saved under
// <vault>/maintenance/consolidation-ledger/. Multi-agent: only on the user's go.
//
// The agents read each old page from a file, never from `git show` output: a shell
// result over about 30,000 characters reaches an agent as a saved-file notice and a
// 2 KB preview, with no error, and most consolidated pages are larger than that.
// The caller writes the files and builds `args` with one command, then fills each
// unit's `notes`:
//   python3 <vault-engine>/maintenance/consolidate-units.py --out <scratch> [--base <commit>] <unit> ...
// Run: Workflow({scriptPath: "<vault-engine>/maintenance/consolidate.workflow.js",
//   args: {vault, base, out, date, units: [{id, pages: [{path, kb, old_file, lines}], notes}]}})
export const meta = {
  name: 'vault-consolidate',
  description: 'Consolidate journal-shaped vault pages: draft rewrite, independent verify, revise (drafts in scratchpad only, no vault writes)',
  phases: [
    { title: 'Draft', detail: 'one agent per unit rewrites its pages to current state; drafts to scratchpad' },
    { title: 'Verify', detail: 'independent read-only verifier: lost / drift / unsupported', model: 'sonnet' },
    { title: 'Revise', detail: 'apply valid findings to the drafts, reject the rest with reasons' },
  ],
}

const V = args.vault
const BASE = args.base
const OUT = args.out
const DATE = args.date

// Before any agent is paid for: args written by hand in the old shape have no files.
for (const u of args.units) for (const p of u.pages) {
  if (typeof p.old_file !== 'string' || !p.old_file || !Number.isInteger(p.lines) || p.lines < 1)
    throw new Error(`unit ${u.id}, ${p.path}: no old_file or lines — build args with maintenance/consolidate-units.py`)
}

// What an agent says it read of each OLD file. Checked in code (unread, below): an
// answer that looks complete can rest on the first part of a long file.
const OLD_READ = { type: 'array', items: { type: 'object', properties: {
  path: { type: 'string' }, last_line: { type: 'integer' } }, required: ['path', 'last_line'] } }

const DRAFT_SCHEMA = {
  type: 'object',
  properties: {
    drafts: { type: 'array', items: { type: 'object', properties: {
      path: { type: 'string' }, draft_file: { type: 'string' },
      old_bytes: { type: 'integer' }, new_bytes: { type: 'integer' } },
      required: ['path', 'draft_file', 'old_bytes', 'new_bytes'] } },
    ledger_file: { type: 'string' },
    uncertain: { type: 'array', items: { type: 'string' } },
    cited_headings_kept: { type: 'array', items: { type: 'string' } },
    old_read: OLD_READ,
    notes: { type: 'string' },
  },
  required: ['drafts', 'ledger_file', 'uncertain', 'old_read', 'notes'],
}

const VERIFY_SCHEMA = {
  type: 'object',
  properties: {
    findings: { type: 'array', items: { type: 'object', properties: {
      kind: { type: 'string', enum: ['LOST', 'DRIFT', 'UNSUPPORTED'] },
      page: { type: 'string' }, old_quote: { type: 'string' }, new_quote: { type: 'string' },
      why: { type: 'string' }, fix: { type: 'string' } },
      required: ['kind', 'page', 'why', 'fix'] } },
    verdict: { type: 'string' },
    old_read: OLD_READ,
  },
  required: ['findings', 'verdict', 'old_read'],
}

const REVISE_SCHEMA = {
  type: 'object',
  properties: {
    applied: { type: 'integer' },
    rejected: { type: 'array', items: { type: 'object', properties: {
      finding: { type: 'string' }, reason: { type: 'string' } }, required: ['finding', 'reason'] } },
    final_drafts: { type: 'array', items: { type: 'object', properties: {
      path: { type: 'string' }, draft_file: { type: 'string' }, new_bytes: { type: 'integer' } },
      required: ['path', 'draft_file', 'new_bytes'] } },
    notes: { type: 'string' },
  },
  required: ['applied', 'rejected', 'final_drafts'],
}

const ADVISOR = 'Call the advisor only if stuck after 2+ serious attempts'
const oldList = (u) => u.pages.map(p => `- ${p.old_file} (the base version of ${p.path}, ${p.kb} KB)`).join('\n')
// The line count stays out of the prompts: the agent reports where it stopped.
const WHOLE = 'A tool result is not always the whole thing: a shell result over about 30,000 characters comes back as "Output too large ... Full output saved to: <file>" with a 2 KB preview, and a Read of a long file as a "PARTIAL view" of its first lines. Read the rest before you use either: the saved file with Read; a long file with `allow_large: true`, or with `offset` from the next line.'
const OLD_READ_ASK = 'old_read (for each page, its vault path and the number of the last line Read returned for its OLD file)'

function draftPrompt(u) {
  return `${ADVISOR}
You consolidate pages of a personal knowledge vault. Vault: ${V} (a git repo; plain markdown under wiki/, English only). Today is ${DATE}.

STRICT WRITE RULE: do not modify, create or delete anything under ${V} — no edits, no commits, no index refresh. Write ONLY under ${OUT}/${u.id}/ (create the directory); the OLD files below are read-only.

OLD — the exact versions you consolidate (base commit ${BASE}), one file per page:
${oldList(u)}
Read each OLD file with the Read tool, whole, to its last line; never print it through the shell. ${WHOLE}

Unit notes: ${u.notes}

What consolidation means here (vault CLAUDE.md §Consolidate):
- A page keeps its CURRENT state, decisions with their reasons, user decisions (often carrying an Italian verbatim quote — keep quotes verbatim), rejected alternatives with their numbers, open items (unchecked boxes) and gotchas that still apply. Session narrative (what was tried in which order), resolved diagnostics, per-session snapshots and superseded or struck-through text leave the page: git keeps every version. End the page's intro with one sentence saying it was consolidated on ${DATE} and that the session record is in \`git log -- <path>\`, the last full version in \`git show ${BASE}:<path>\`.
- Resolve staleness inside the page: when a later dated section supersedes an earlier statement, keep only the current one and say since when. If neither the page nor other vault pages tell you whether a statement is still current, KEEP it and list it as uncertain.
- Do not invent facts, numbers, dates or commands. Do not touch live systems (no ssh, kubectl, tailscale, network calls). Reading other vault pages (\`git -C ${V} show ${BASE}:<path>\`, \`git -C ${V} grep ... ${BASE} -- wiki\`) is fine and encouraged, to see what is canonical where.
- The page's FIRST sentence after the H1 says what the thing is — it becomes the prefix of every retrieval chunk of the page.
- Frontmatter: keep every field, the \`relations:\` block byte-for-byte, and \`address:\`; set \`updated: ${DATE}\` and add \`consolidated: ${DATE}\` right after it. Keep \`description:\` unless it is now wrong.
- Keep, worded exactly as before, every heading another page cites with \`§\` (find them: \`git -C ${V} grep -n -E "\\\\[\\\\[([^]|]*/)?<slug>(\\\\|[^]]*)?\\\\]\\\\][^.]{0,6}§" ${BASE} -- wiki\`). Keep every [[wikilink]] target the old page linked, at least once. Open items stay as a checklist; closed items leave (their lasting result stays in the right section).
- Prefer present-tense statements with "since YYYY-MM-DD" over dated session headings; group by topic (state, configuration, decisions, gotchas, open items), not by session.
- A fact that belongs on another page (a procedure that has a runbook, or a block duplicated on a canonical page) is replaced by one line + [[link]]; never keep the same block on two pages.

Deliverables, all under ${OUT}/${u.id}/:
1. For each page, the full new file at ${OUT}/${u.id}/<basename of its path>.
2. ${OUT}/${u.id}/ledger.md: one line per old section or block — "old heading (bytes) → kept / rewritten / moved to X / left to git (why)" — plus every dropped statement that carried a number or a decision, with where it went.

Return the structured result: drafts (vault path, draft file, old and new byte sizes), the ledger path, the uncertain statements (quote + why), the cited headings you kept, ${OLD_READ_ASK}, short notes.`
}

function verifyPrompt(u, d) {
  return `${ADVISOR}
You are an independent, skeptical verifier of a wiki page rewrite. READ-ONLY: do not edit, create or delete any file anywhere.

Vault: ${V} (plain markdown, English). Convention (vault CLAUDE.md §Consolidate): a page keeps the current state, decisions with reasons, user decisions, rejected alternatives with their numbers, open items and live gotchas; session narrative leaves because git keeps every version.

OLD versions — the files at base commit ${BASE}, one per page:
${oldList(u)}
NEW versions (drafts):
${d.drafts.map(x => `- ${x.draft_file} (for ${x.path})`).join('\n')}
Ledger: ${d.ledger_file}
Pages the new version points to may hold moved material: read them (\`git -C ${V} show ${BASE}:<path>\`) before calling something lost.
${WHOLE}

Read each OLD file completely with the Read tool (never through the shell), then the NEW one and the ledger. Report:
1. LOST — a statement in OLD that is (a) still current as of ${DATE} (a later dated section can supersede an earlier one; superseded, deleted, retired, abandoned or struck-through items are NOT current), (b) absent from NEW and from the pages it points to, and (c) not deliberately left to git by the ledger as session narrative or snapshot. Only what a future session would need: configuration facts, gotchas, decisions and their reasons, user decisions, open to-dos, numbers that drive a decision.
2. DRIFT — a decision, user decision, number, date or causal claim that NEW states differently (weaker, stronger, wrong number or date, lost qualifier, wrong attribution).
3. UNSUPPORTED — a factual statement in NEW that neither OLD nor a page it points to supports (pointers excepted).
Also check: frontmatter preserved (relations block identical to OLD), every heading other pages cite with § kept (\`git -C ${V} grep ... ${BASE} -- wiki\`), every old wikilink target still linked.
Be strict and specific: for each finding give the page, the verbatim OLD quote (max 200 chars), the NEW quote if relevant, why it matters in one sentence, and the exact fix. At most 25 findings, most important first. End with a one-line verdict. Also return ${OLD_READ_ASK}.`
}

function revisePrompt(u, d, v) {
  return `${ADVISOR}
You revise draft rewrites of vault pages after an independent verification. Write ONLY the draft files and the ledger listed below (all under ${OUT}/${u.id}/); do not touch ${V}.

Drafts:
${d.drafts.map(x => `- ${x.draft_file} (for ${x.path})`).join('\n')}
Ledger: ${d.ledger_file}
OLD versions — the files at base commit ${BASE} (read-only: Read them or search them with Grep, never print them through the shell):
${oldList(u)}
${WHOLE}

Verifier findings (JSON):
${JSON.stringify(v.findings, null, 1)}

For each finding, check it against OLD (and any page it cites). If it is correct, apply the fix in the draft, keeping the consolidation rules: current state, decisions with reasons, user decisions verbatim, open items as a checklist, cited § headings worded as before, the relations block untouched, no invented facts. If it is wrong — OLD does not say that, the statement is superseded, or the ledger deliberately left it to git as narrative — reject it with a one-sentence reason. Append a "## Verifier findings" section to the ledger listing what you applied (one line each) and what you rejected (with the reason). Return the structured result.`
}

// The unit's pages whose OLD file the agent does not report reading to its last
// non-empty line (no entry counts as unread). It shows that the end was reached,
// not that every line before it was read. An agent may give one entry per Read
// call of a long file: the furthest one counts.
const unread = (u, r) => u.pages.filter(p => {
  const last = (Array.isArray(r.old_read) ? r.old_read : [])
    .filter(x => x && typeof x.path === 'string' && Number.isInteger(x.last_line) &&
      (x.path === p.path || x.path === p.old_file || x.path.endsWith('/' + p.path)))
    .reduce((m, x) => Math.max(m, x.last_line), 0)
  return last < p.lines
}).map(p => p.path)
const cutShort = (u, stage, r) => {
  const pages = unread(u, r)
  return pages.length ? { unit: u.id, error: `${stage}-incomplete`, unread: pages } : null
}

phase('Draft')
// A dead agent (quota, API error) returns null: the unit becomes an error entry
// that the later stages pass through, so the other units' results survive and
// the caller sees which unit to resume. An answer built on a partial read of an
// OLD file becomes an error entry too, before anything relies on it: a verifier
// that saw the first part of a page has nothing to report as lost, and zero
// findings would otherwise pass the draft unrevised.
const results = await pipeline(
  args.units,
  (u) => agent(draftPrompt(u), { label: `draft:${u.id}`, phase: 'Draft', schema: DRAFT_SCHEMA })
    .then(d => !d ? { unit: u.id, error: 'draft' } : cutShort(u, 'draft', d) || d),
  (d, u) => d.error ? d : agent(verifyPrompt(u, d), { label: `verify:${u.id}`, phase: 'Verify', schema: VERIFY_SCHEMA, model: 'sonnet', effort: 'high' })
    .then(v => !v ? { unit: u.id, error: 'verify' } : cutShort(u, 'verify', v) || { d, v }),
  (x, u) => {
    if (x.error) return x
    const { d, v } = x
    if (!v.findings.length) {
      return { unit: u.id, draft: d, verify: v, revise: { applied: 0, rejected: [], final_drafts: d.drafts, notes: 'no findings' } }
    }
    return agent(revisePrompt(u, d, v), { label: `revise:${u.id}`, phase: 'Revise', schema: REVISE_SCHEMA, effort: 'high' })
      .then(r => (r ? { unit: u.id, draft: d, verify: v, revise: r } : { unit: u.id, error: 'revise' }))
  },
)
const all = results.map((r, i) => r || { unit: args.units[i].id, error: 'stage threw' })
const done = all.filter(r => !r.error)
const errored = all.filter(r => r.error)
log(`${done.length}/${args.units.length} units finished`)
const dead = errored.filter(r => !r.unread)
const cut = errored.filter(r => r.unread)
if (dead.length) log(`unfinished units (resume to re-run them): ${dead.map(r => `${r.unit} (${r.error})`).join(', ')}`)
// A resume replays an agent's answer from its cache, so it would return the same partial read.
if (cut.length) log(`units stopped before the end of an OLD file (run them again in a new run, not a resume): ${cut.map(r => `${r.unit} (${r.error}: ${r.unread.join(', ')})`).join('; ')}`)
return done.map(r => ({
  unit: r.unit,
  drafts: r.revise.final_drafts,
  ledger: r.draft.ledger_file,
  uncertain: r.draft.uncertain,
  findings: r.verify.findings.length,
  verdict: r.verify.verdict,
  applied: r.revise.applied,
  rejected: r.revise.rejected,
  notes: [r.draft.notes, r.revise.notes].filter(Boolean).join(' | '),
})).concat(errored.map(r => (r.unread ? { unit: r.unit, error: r.error, unread: r.unread } : { unit: r.unit, error: r.error })))
