import { Demo } from "@/components/multimodal-sentiment/demo";
import { Results } from "@/components/multimodal-sentiment/results";
import { Shell } from "@/components/shell";
import { More } from "@/components/ui/tip";

export const metadata = { title: "multimodal sentiment analysis / nlp & cv lab" };

const code = "https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/15-multimodal-sentiment";
const report = `${code.replace("/tree/", "/blob/")}/report/report.pdf`;
const hub = "https://huggingface.co/manasrpandya/mvsa-fusion-onnx";

export default function Page() {
  return (
    <Shell slug="multimodal-sentiment">
      <p className="-mt-4 mb-8 max-w-2xl leading-relaxed">
        see whether a caption and a photo feel positive, neutral or negative, with models that run in your browser.
      </p>
      <Demo />
      <Results />
      <section className="mt-12 max-w-3xl">
        <h2 className="mb-3 font-serif text-2xl">details</h2>
        <div className="border-t border-line">
          <More title="what does the combined model do?">
            <p>two small classifiers score the caption and photo separately. a third model compares the inputs
              and chooses how to blend their scores for each post.</p>
            <p>the models read your photo and caption in a background thread. the first run downloads the
              model files and keeps them in the browser cache when space is available. the cpu model
              files are about 280 MB in total.</p>
          </More>
          <More title="where does it fall short?">
            <p>the caption encoder is tuned for English twitter. a caption can be sarcastic,
              a photo can be ambiguous, and the model may give either input too much weight.
              the benchmark leaves out posts where people called one part positive and the other negative.</p>
          </More>
          <More title="report, code and model">
            <p><a className="underline" href={report}>report (pdf)</a> ·{" "}
              <a className="underline" href={code}>code</a> ·{" "}
              <a className="underline" href={hub}>fusion model (ONNX)</a></p>
            <p>sample photos from{" "}
              <a className="underline" href="https://scikit-image.org/docs/0.25.x/api/skimage.data.html">scikit-image</a>
              {" "}and the{" "}
              <a className="underline" href="https://commons.wikimedia.org/wiki/File:Texas_Army_National_Guard_Hurricane_Harvey_Response.jpg">
                Texas army national guard
              </a>.</p>
          </More>
        </div>
      </section>
    </Shell>
  );
}
