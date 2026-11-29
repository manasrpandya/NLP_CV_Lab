// registry of all lab tasks. each project only edits its own entry.
export type st = "live" | "wip" | "todo";

export type proj = {
  n: number;
  slug: string;
  title: string;
  area: "nlp" | "cv" | "multi";
  blurb: string;
  status: st;
};

export const projs: proj[] = [
  {
    n: 1,
    slug: "image-captioning",
    title: "image caption generation",
    area: "multi",
    blurb: "turn a photo into a caption and tap a word to see where the model looked, in your browser.",
    status: "live",
  },

  {
    n: 2,
    slug: "translation",
    title: "seq2seq translation",
    area: "nlp",
    blurb: "translate english to hindi and see which words the model focuses on.",
    status: "live",
  },

  {
    n: 3,
    slug: "summarization",
    title: "text summarization",
    area: "nlp",
    blurb: "shorten news to a few sentences, then check them against the text.",
    status: "live",
  },

  {
    n: 4,
    slug: "question-answering",
    title: "question answering",
    area: "nlp",
    blurb: "ask about a text, get the answer highlighted, or be told it isn't there.",
    status: "live",
  },

  {
    n: 5,
    slug: "grammar-correction",
    title: "grammar error correction",
    area: "nlp",
    blurb: "underline possible grammar errors and review each suggested fix.",
    status: "live",
  },

  {
    n: 6,
    slug: "emotion-classification",
    title: "text emotion classification",
    area: "nlp",
    blurb: "28-way multi-label emotions, running in your browser.",
    status: "live",
  },

  {
    n: 7,
    slug: "bilateral-denoising",
    title: "bilateral image denoising",
    area: "cv",
    blurb: "classic and learned bilateral filters, live on the gpu.",
    status: "live",
  },

  {
    n: 8,
    slug: "facial-landmarks",
    title: "eye detection & facial landmarks",
    area: "cv",
    blurb: "compare a classic eye detector with a trained landmark model.",
    status: "live",
  },

  {
    n: 9,
    slug: "activity-recognition",
    title: "human activity recognition",
    area: "cv",
    blurb: "recognise actions in short clips and see which frames shaped the prediction.",
    status: "live",
  },

  {
    n: 10,
    slug: "vehicle-counting",
    title: "vehicle detection & counting",
    area: "cv",
    blurb: "compare a traffic-trained detector with a general-purpose model on four annotated clips.",
    status: "live",
  },

  {
    n: 11,
    slug: "vqa",
    title: "visual question answering",
    area: "multi",
    blurb: "compare short answers and free-form replies, with image-region maps.",
    status: "live",
  },

  {
    n: 12,
    slug: "table-extraction",
    title: "table detection & extraction",
    area: "cv",
    blurb: "find tables in documents and pull out the data.",
    status: "live",
  },

  {
    n: 13,
    slug: "signboard-ocr",
    title: "signboard text recognition & translation",
    area: "multi",
    blurb: "find words in sign photos and translate between english and hindi.",
    status: "live",
  },

  {
    n: 14,
    slug: "product-recognition",
    title: "product recognition & description",
    area: "multi",
    blurb: "identify fashion items, find similar products and draft a listing.",
    status: "live",
  },

  {
    n: 15,
    slug: "multimodal-sentiment",
    title: "multimodal sentiment analysis",
    area: "multi",
    blurb: "see what changes when a photo and a caption tell different stories.",
    status: "live",
  },
];

export const pad = (n: number) => String(n).padStart(2, "0");
export const bySlug = (s: string) => projs.find((p) => p.slug === s);
