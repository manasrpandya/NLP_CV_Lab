export type Span = { start: number; end: number };
export type Edit = Span & { before: string; after: string; tag: string };
type Word = Span & { text: string };

const tokenPattern = /[\p{L}\p{M}\p{N}]+(?:[’'][\p{L}\p{M}\p{N}]+)*|[^\s]/gu;

export function words(text: string): Word[] {
  return Array.from(text.matchAll(tokenPattern), (m) => ({
    text: m[0], start: m.index, end: m.index + m[0].length,
  }));
}

const articles = new Set(["a", "an", "the"]);
const prepositions = new Set(["in", "at", "on", "of", "for", "from", "to", "with", "by", "into", "about"]);
const verbGroups = [
  ["am", "is", "are", "be", "been", "being", "was", "were"],
  ["have", "has", "had", "having"],
  ["do", "does", "did", "done", "doing"],
  ["go", "goes", "went", "gone", "going"],
  ["see", "sees", "saw", "seen", "seeing"],
  ["eat", "eats", "ate", "eaten", "eating"],
  ["come", "comes", "came", "coming"],
  ["take", "takes", "took", "taken", "taking"],
  ["write", "writes", "wrote", "written", "writing"],
  ["make", "makes", "made", "making"],
  ["run", "runs", "ran", "running"],
  ["buy", "buys", "bought", "buying"],
].map((group) => new Set(group));

function near(a: string, b: string) {
  if (Math.abs(a.length - b.length) > 1) return false;
  const i = Array.from(a).findIndex((c, j) => c !== b[j]);
  if (i === -1) return b.length === a.length + 1;
  return a.slice(i + 1) === b.slice(i + 1) ||
    a.slice(i + 1) === b.slice(i) || a.slice(i) === b.slice(i + 1) ||
    (a[i] === b[i + 1] && b[i] === a[i + 1] && a.slice(i + 2) === b.slice(i + 2));
}

function tag(before: string, after: string) {
  const a = before.trim();
  const b = after.trim();
  if (a && b && a.toLowerCase() === b.toLowerCase()) return "capitalization";
  if (!/[\p{L}\p{N}]/u.test(a + b)) return "punctuation";

  const from = a.toLowerCase();
  const to = b.toLowerCase();
  const oneOf = (set: Set<string>) => (!from || set.has(from)) && (!to || set.has(to));
  if (oneOf(articles)) return "article";
  if (oneOf(prepositions)) return "preposition";
  if (verbGroups.some((set) => from && to && oneOf(set))) {
    if (/(?:^| )(was|were|had|did|went|saw|ate|came|took|wrote|made|ran|bought)$/.test(from) !==
        /(?:^| )(was|were|had|did|went|saw|ate|came|took|wrote|made|ran|bought)$/.test(to)) return "verb tense";
    return "verb form";
  }
  const [short, long] = from.length <= to.length ? [from, to] : [to, from];
  if (short && [short + "ed", short + "d", short + "ing", short.replace(/e$/, "") + "ing"].includes(long)) {
    return "verb tense or form";
  }
  if (short && [short + "s", short + "es", short.replace(/y$/, "ies")].includes(long)) {
    return "word ending";
  }
  if (/^\p{L}+$/u.test(from) && /^\p{L}+$/u.test(to) && short.length >= 4 && near(short, long)) {
    return "possible spelling";
  }
  return "wording";
}

export function diff(source: string, target: string, offset = 0): Edit[] {
  const a = words(source);
  const b = words(target);
  const lcs = Array.from({ length: a.length + 1 }, () => new Uint16Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      lcs[i][j] = a[i].text === b[j].text ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
    }
  }

  const edits: Edit[] = [];
  let start = 0;
  let targetStart = 0;
  const add = (end: number, targetEnd: number) => {
    let before = source.slice(start, end);
    let after = target.slice(targetStart, targetEnd);
    if (before === after || (!before.trim() && !after.trim())) return;
    let pos = start;
    while (before && after && before[0] === after[0] && /\s/.test(before[0])) {
      pos++;
      before = before.slice(1);
      after = after.slice(1);
    }
    while (before && after && before.at(-1) === after.at(-1) && /\s/.test(before.at(-1)!)) {
      before = before.slice(0, -1);
      after = after.slice(0, -1);
    }
    edits.push({ start: offset + pos, end: offset + pos + before.length, before, after, tag: tag(before, after) });
  };

  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    if (a[i].text === b[j].text) {
      add(a[i].start, b[j].start);
      start = a[i++].end;
      targetStart = b[j++].end;
    } else if (lcs[i + 1][j] >= lcs[i][j + 1]) {
      i++;
    } else {
      j++;
    }
  }
  add(source.length, target.length);
  return edits;
}
