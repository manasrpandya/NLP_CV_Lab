import { Shell } from "@/components/shell";
import { Demo } from "@/components/product-recognition/demo";
import { Results } from "@/components/product-recognition/results";
import { More } from "@/components/ui/tip";
import catalogue from "@/public/product-recognition/catalogue.json";

export const metadata = { title: "product recognition & description / nlp & cv lab" };
const code = "https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/14-product-recognition";
const report = "https://github.com/manasrpandya/NLP_CV_Lab/blob/main/projects/14-product-recognition/report/report.pdf";

export default function Page() {
  return (
    <Shell slug="product-recognition">
      <p className="-mt-4 mb-8 max-w-2xl text-sm leading-relaxed">
        pick a product photo to see what it is, find similar items and write a short listing. it runs in your browser.
      </p>
      <Demo data={catalogue} />
      <Results />
      <section className="mt-12 max-w-2xl border-t border-line" aria-label="project details">
        <More title="how are similar products found?">
          <p>CLIP turns each photo into a list of numbers. the demo compares those numbers with 256 saved catalogue items and shows the closest four.</p>
        </More>
        <More title="how does the title writer work?">
          <p>a small GRU trained on catalogue titles reads the five predicted labels and writes a title one word at a time. the title shown here keeps only words supported by the predicted type, colour and audience. the description takes those same labels and puts them into a plain or marketing sentence.</p>
        </More>
        <More title="where does it fall short?">
          <p>the models learned from studio photos of fashion items. busy backgrounds and unfamiliar products can still get confident guesses. the listing follows the predicted labels, so a wrong label can still lead to a wrong title or description.</p>
        </More>
        <More title="report, code and models">
          <p className="flex flex-wrap gap-x-4 gap-y-1">
            <a className="underline" href={report}>report</a>
            <a className="underline" href={code}>code</a>
            <a className="underline" href="https://huggingface.co/manasrpandya/product-vision-onnx">recognition models</a>
            <a className="underline" href="https://huggingface.co/manasrpandya/product-title-onnx">title model</a>
            <a className="underline" href="https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small">photo source</a>
          </p>
        </More>
      </section>
    </Shell>
  );
}
