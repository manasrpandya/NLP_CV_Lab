import { Shell } from "@/components/shell";
import { Demo } from "@/components/grammar-correction/demo";
import { Results } from "@/components/grammar-correction/results";
import { More } from "@/components/ui/tip";
import { models } from "@/lib/grammar-correction/protocol";

export const metadata = { title: "grammar error correction / nlp & cv lab" };

const code = "https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/05-grammar-correction";
const report = "https://github.com/manasrpandya/NLP_CV_Lab/blob/main/projects/05-grammar-correction/report/report.pdf";

export default function Page() {
  return (
    <Shell slug="grammar-correction">
      <p className="-mt-4 mb-8 max-w-2xl leading-relaxed">
        spot possible grammar errors and review suggested fixes, all in your browser.
      </p>
      <Demo />
      <Results />
      <section className="mt-14">
        <h2 className="font-serif text-3xl tracking-tight">details</h2>
        <div className="mt-4 border-t border-line">
          <More title="how do the two models work?">
            <p>ELECTRA scores each word for signs of an error. T5 reads a full sentence and suggests a revised version.
              the site lines up the original and revised words so you can accept or reject individual changes.</p>
          </More>
          <More title="where did the training examples come from?">
            <p>the models learned from W&amp;I+LOCNESS, a collection of english learner writing with human corrections.
              the comparison uses held-out passages from BEA-2019 and a separate fluency set called JFLEG.</p>
          </More>
          <More title="where does it fall short?">
            <p>the checker can underline correct words or miss errors. the grammar model may change wording you want
              to keep. review edits for names, quotations and sentences whose meaning matters.</p>
          </More>
          <More title="report, code and models">
            <p>
              <a className="underline" href={report}>report</a> ·{" "}
              <a className="underline" href={code}>code</a> ·{" "}
              <a className="underline" href={`https://huggingface.co/${models.detector}`}>word checker</a> ·{" "}
              <a className="underline" href={`https://huggingface.co/${models.corrector}`}>grammar model</a>
            </p>
          </More>
        </div>
      </section>
    </Shell>
  );
}
