import { Shell, repo } from "@/components/shell";
import { More } from "@/components/ui/tip";
import { Demo } from "@/components/vqa/demo";
import { Results } from "@/components/vqa/results";

export const metadata = { title: "visual question answering / nlp & cv lab" };

const project = "projects/11-vqa";
const head = "https://huggingface.co/manasrpandya/vqa-clip-head-onnx";

export default function Page() {
  return (
    <Shell slug="vqa">
      <p className="-mt-4 mb-7 max-w-2xl text-sm leading-relaxed">
        ask a question about a picture and see which parts change the answer, all in your browser.
      </p>
      <Demo />
      <Results />
      <section className="mt-10 max-w-3xl" aria-labelledby="vqa-details">
        <h2 id="vqa-details" className="mb-4 font-serif text-2xl">details</h2>
        <div className="border-t border-line">
          <More title="how does the fast model answer?">
            <p>CLIP turns the picture and question into two lists of numbers. our small classifier combines them and scores the answers it saw most often during training.</p>
          </More>
          <More title="how does the image map work?">
            <p>we cover nine squares one at a time and ask the same question again. the fast map highlights drops in the original answer score. the detailed map highlights changes in the written answer.</p>
          </More>
          <More title="where can answers go wrong?">
            <p>small objects, text and counting can be hard. the fast mode may choose a common answer when the right one is outside its vocabulary. the detailed mode can write a plausible answer even when the picture is unclear.</p>
          </More>
          <More title="report, code and model">
            <p className="flex flex-wrap gap-x-4 gap-y-1">
              <a className="underline" href={`${repo}/blob/main/${project}/report/report.pdf`}>report PDF</a>
              <a className="underline" href={`${repo}/tree/main/${project}`}>code and results</a>
              <a className="underline" href={head}>ONNX head</a>
            </p>
            <p>sample photo credits go to Stefan van der Walt (cat), Rachel Michetti (coffee), and NASA (astronaut). <a className="underline" href="https://scikit-image.org/docs/stable/api/skimage.data.html">source and licences</a></p>
          </More>
        </div>
      </section>
    </Shell>
  );
}
