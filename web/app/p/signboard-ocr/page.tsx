import { Shell, repo } from "@/components/shell";
import { Demo } from "@/components/signboard-ocr/demo";
import { Results } from "@/components/signboard-ocr/results";
import { More } from "@/components/ui/tip";

export const metadata = { title: "signboard text recognition & translation / nlp & cv lab" };

export default function Page() {
  const code = `${repo}/tree/main/projects/13-signboard-ocr`;
  const report = `${repo}/blob/main/projects/13-signboard-ocr/report/report.pdf`;
  return (
    <Shell slug="signboard-ocr">
      <p className="-mt-4 mb-8 max-w-2xl text-sm leading-relaxed">
        turn a sign photo into copyable text and see its translation on the sign, right in your browser.
      </p>
      <Demo />
      <Results />
      <section className="mt-12 max-w-2xl">
        <h2 className="mb-3 font-serif text-3xl tracking-tight">details</h2>
        <div className="border-t border-line">
          <More title="how does the page read a sign?">
            <p>one model looks for text regions. a second model straightens and reads the crops, using a different alphabet for each direction. the translator gets nearby words together so it can use their context.</p>
          </More>
          <More title="where does it fall short?">
            <p>small, blurred or curved text can be missed. errors from the reader carry into translation, and words from separate signs can be grouped together. select a word to see which part of the photo it came from.</p>
          </More>
          <More title="where are the photos and models from?">
            <p>the sample photos are sign crops from <a className="underline" href="https://huggingface.co/datasets/dlxjj/ICDAR2015">ICDAR 2015</a> and <a className="underline" href="https://huggingface.co/datasets/darknight054/indicstr12-full">IndicSTR12</a>. the reader uses PaddleOCR and the translator uses OPUS-MT. the browser downloads the models when you run the demo.</p>
          </More>
          <More title="report, code and models">
            <p><a className="underline" href={report}>pdf report</a> · <a className="underline" href={code}>code and benchmark</a> · <a className="underline" href="https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx">PaddleOCR</a> · <a className="underline" href="https://huggingface.co/Xenova/opus-mt-en-hi">english to hindi model</a> · <a className="underline" href="https://huggingface.co/Xenova/opus-mt-hi-en">hindi to english model</a></p>
          </More>
        </div>
      </section>
    </Shell>
  );
}
