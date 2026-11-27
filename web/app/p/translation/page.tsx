import { Demo } from "@/components/translation/demo";
import { Results } from "@/components/translation/results";
import { Shell } from "@/components/shell";
import { More } from "@/components/ui/tip";

export const metadata = { title: "english to hindi translation / nlp & cv lab" };

const code = "https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/02-translation";
const report = "https://github.com/manasrpandya/NLP_CV_Lab/blob/main/projects/02-translation/report/report.pdf";
const model = "https://huggingface.co/manasrpandya/en-hi-mt-onnx";

export default function Page() {
  return (
    <Shell slug="translation">
      <p className="-mt-4 mb-8 max-w-2xl leading-relaxed">
        translate english into hindi in your browser and see which english words the model paid attention to.
      </p>
      <Demo />
      <Results />
      <section className="mt-14 max-w-2xl">
        <h2 className="font-serif text-3xl">details</h2>
        <div className="mt-4 border-t border-line">
          <More title="how were the models trained?">
            <p>
              the small models started from scratch and learned from cleaned english and hindi pairs from IIT Bombay.
              our browser model started from Helsinki-NLP&apos;s Marian checkpoint and trained further on those pairs.
            </p>
          </More>
          <More title="what do the highlights mean?">
            <p>
              the highlights come from the last decoder layer, averaged across its attention heads.
              a darker mark means a higher weight as the model wrote the selected word.
              reordering and multiword expressions can spread the weight across several words.
            </p>
          </More>
          <More title="where does it fall short?">
            <p>
              short inputs work best in this demo. check names, numbers and negation against the original
              when those details matter. translating whole documents is outside the input limit.
            </p>
          </More>
          <More title="report, code and model">
            <div className="flex flex-wrap gap-4">
              <a className="underline" href={report}>report</a>
              <a className="underline" href={code}>code</a>
              <a className="underline" href={model}>browser model</a>
            </div>
          </More>
        </div>
      </section>
    </Shell>
  );
}
