import { Shell } from "@/components/shell";
import { More } from "@/components/ui/tip";
import { Demo } from "@/components/vehicle-counting/demo";
import { Results } from "@/components/vehicle-counting/results";

export const metadata = { title: "vehicle detection & counting / nlp & cv lab" };

const code = "https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/10-vehicle-counting";
const report = "https://github.com/manasrpandya/NLP_CV_Lab/blob/main/projects/10-vehicle-counting/report/report.pdf";
const model = "https://huggingface.co/manasrpandya/traffic-det-onnx";
const source = "https://huggingface.co/datasets/kalyan1729/trafficmanagementdataset";

export default function Page() {
  return (
    <Shell slug="vehicle-counting">
      <p className="-mt-4 mb-7 max-w-2xl text-sm leading-relaxed">
        draw a line on a traffic video and count the vehicles that cross it, right in your browser.
      </p>
      <Demo />
      <Results />
      <section className="mb-8 mt-14 max-w-4xl">
        <h2 className="mb-2 font-serif text-2xl">details</h2>
        <div className="border-t border-line">
          <More title="how does the line count work?">
            <p>the detector draws a box around each vehicle. the tracker links those boxes across frames and gives
              each vehicle an id. the bottom middle of the box has to move from one side of the line to the other.
              each id can count once, in its first crossing direction.</p>
          </More>
          <More title="where does it fall short?">
            <p>headlights can hide the shape of a vehicle, and two vehicles can overlap long enough for the tracker
              to lose an id. a line through a clear stretch of road gives the boxes more room to stay distinct.</p>
          </More>
          <More title="how were the two detectors tested?">
            <p>both detectors saw the same 320-pixel inputs in the benchmark. the general-purpose browser model
              uses the published 640-pixel ONNX conversion, which has a smaller download because its weights
              are quantized.</p>
          </More>
          <More title="report, code and model">
            <p>the sample clips come from UA-DETRAC (wen et al.), trimmed and re-encoded from the hub mirror.</p>
            <p className="flex flex-wrap gap-x-4 gap-y-1">
              <a className="underline" href={report}>report</a>
              <a className="underline" href={code}>code</a>
              <a className="underline" href={model}>ONNX model</a>
              <a className="underline" href={source}>clip source (CC BY 4.0)</a>
            </p>
          </More>
        </div>
      </section>
    </Shell>
  );
}
