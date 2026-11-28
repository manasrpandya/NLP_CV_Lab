import { Demo } from "@/components/facial-landmarks/demo";
import { Results } from "@/components/facial-landmarks/results";
import { Shell, repo } from "@/components/shell";
import { More } from "@/components/ui/tip";

export const metadata = { title: "eye detection & facial landmarks / nlp & cv lab" };

const project = "projects/08-facial-landmarks";
const hub = "https://huggingface.co/manasrpandya/face-landmarks-onnx";

export default function Page() {
  return (
    <Shell slug="facial-landmarks">
      <p className="-mt-4 mb-7 max-w-2xl text-sm leading-relaxed">
        pick a photo to find faces, trace their features and see which eyes look open. it runs in your browser.
      </p>
      <Demo />
      <Results />
      <section className="mt-10 max-w-3xl" aria-labelledby="landmark-details">
        <h2 id="landmark-details" className="mb-4 font-serif text-2xl">details</h2>
        <div className="border-t border-line">
          <More title="how are the features found?">
            <p>both modes start with the same face finder. the classic detector scans for dark and light patterns. the landmark model makes a small location map for each feature and places the point at its peak.</p>
          </More>
          <More title="where can it go wrong?">
            <p>a face turned far to the side, a tiny face in a crowd or an eye behind glasses can lead to a wrong mark or a missed face. the pupil cue is approximate and has only been checked visually.</p>
          </More>
          <More title="report, code and model">
            <p className="flex flex-wrap gap-x-4 gap-y-1">
              <a className="underline" href={`${repo}/blob/main/${project}/report/report.pdf`}>report PDF</a>
              <a className="underline" href={`${repo}/tree/main/${project}`}>code and results</a>
              <a className="underline" href={hub}>ONNX model</a>
            </p>
            <p>the sample photos are from NASA. the classic mode uses the <a className="underline" href="/facial-landmarks/eye-cascade-license.txt">OpenCV eye cascade</a>.</p>
          </More>
        </div>
      </section>
    </Shell>
  );
}
