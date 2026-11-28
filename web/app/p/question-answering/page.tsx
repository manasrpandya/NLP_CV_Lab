import { Shell } from "@/components/shell";
import { Demo } from "@/components/question-answering/demo";
import { Results } from "@/components/question-answering/results";
import { More } from "@/components/ui/tip";

export const metadata = { title: "question answering / nlp & cv lab" };

const report =
  "https://github.com/manasrpandya/NLP_CV_Lab/blob/main/projects/04-question-answering/report/report.pdf";
const code = "https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/04-question-answering";
const hub = "https://huggingface.co/manasrpandya/squad2-qa-onnx";

export default function Page() {
  return (
    <Shell slug="question-answering">
      <p className="-mt-4 mb-8 max-w-2xl text-sm leading-relaxed">
        paste a text, ask a question about it, and the model highlights the answer in the text. if the answer isn&apos;t
        there, it says so instead of making something up. everything runs in your browser, nothing you type is uploaded.
      </p>
      <Demo />
      <Results />
      <section className="mt-16 max-w-2xl">
        <h2 className="font-serif text-3xl tracking-tight">details</h2>
        <div className="mt-4 border-t border-line">
          <More title="what kind of question answering is this?">
            <p>
              it is &ldquo;extractive&rdquo;: the model never writes an answer, it only points at a stretch of the text you
              gave it. so it can&apos;t answer from general knowledge, and it can&apos;t combine two facts into a new
              sentence. in exchange the answer is always something you can check against the text.
            </p>
          </More>
          <More title="how does it know when there is no answer?">
            <p>
              the model was trained on SQuAD 2.0, where about a third of the questions have no answer in their passage.
              next to every span it scores a special &ldquo;no answer&rdquo; option. if the best span doesn&apos;t beat that
              option by a margin, it abstains. the margin was tuned on one half of the validation articles and checked on
              the other half.
            </p>
          </More>
          <More title="how was the small model made?">
            <p>
              a big model (roberta-large, 355M weights) already trained for this was used as a teacher. a small model
              (MiniLMv2, 40M weights) was trained to copy the teacher&apos;s start and end scores as well as the labelled
              answers. this is called knowledge distillation. the result was stored in 8 bits per weight to fit in about 39
              mb and runs here with transformers.js.
            </p>
          </More>
          <More title="how does whole-document mode work?">
            <p>
              the text is cut into overlapping chunks of about 100 words. a small search model (all-MiniLM-L6-v2, 22 mb) and
              plain word matching (BM25) both rank the chunks for your question, and the two rankings are added up. the best
              few chunks are read by the answer model, and the answer with the strongest score wins. the report compares the
              search methods and how much accuracy this loses against reading everything.
            </p>
          </More>
          <More title="where does it fall short?">
            <p>
              it only knows the text in front of it, so questions that need adding up, comparing, or outside knowledge go
              wrong. it was trained on wikipedia paragraphs, so news, forums and very technical text are read less reliably.
              a confident wrong answer is possible, especially when the text names several similar things (two dates, two
              people).
            </p>
          </More>
          <More title="report, code and model">
            <p>
              the full write-up with all experiments is in the{" "}
              <a className="underline" href={report}>
                report
              </a>
              , the code is on{" "}
              <a className="underline" href={code}>
                github
              </a>{" "}
              and the model on the{" "}
              <a className="underline" href={hub}>
                hugging face hub
              </a>
              . sample texts are shortened from wikipedia articles and shared under cc by-sa 4.0.
            </p>
          </More>
        </div>
      </section>
    </Shell>
  );
}
