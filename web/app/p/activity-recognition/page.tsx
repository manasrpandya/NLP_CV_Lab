import { Demo } from "@/components/activity-recognition/demo";
import { Results } from "@/components/activity-recognition/results";
import { Shell, repo } from "@/components/shell";
import { More } from "@/components/ui/tip";
import data from "@/lib/activity-recognition/results.json";
import { methods } from "@/lib/activity-recognition/types";
import credits from "@/public/activity-recognition/credits.json";

export const metadata = { title: "human activity recognition / nlp & cv lab" };

const project = "projects/09-activity-recognition";
const hub = "https://huggingface.co/manasrpandya/har-temporal-onnx";

export default function Page() {
  const recommended = methods.find(({ id }) => id === data.best)?.id ?? "mean";
  return (
    <Shell slug="activity-recognition">
      <p className="-mt-4 mb-8 max-w-2xl text-sm leading-relaxed">
        pick a short clip to see what action the model recognises and which moments helped it decide, all in your browser.
      </p>
      <Demo recommended={recommended} />
      <Results data={data} />
      <section className="mt-14 max-w-2xl">
        <h2 className="mb-3 font-serif text-2xl">details</h2>
        <div className="border-t border-line">
          <More title="how does it recognise an action?">
            <p>
              the same image model, DINOv2, turns each sampled frame into a list of visual features.
              the average, sequence (GRU) and attention (temporal transformer) methods read those features to predict one of eight actions.
            </p>
            <p>
              the best label marks the method picked on separate validation clips. the browser runs both models
              in a worker, using WebGPU when available or WebAssembly on the CPU.
            </p>
          </More>
          <More title="where does it fall short?">
            <p>
              the model always picks from the eight actions it learned. if the clip shows a different action, it can still
              give a high score to one of the eight. quick movements can land between sampled frames, and backgrounds
              or equipment can sway the result.
            </p>
          </More>
          <More title="sample clip credits">
            <ul className="space-y-2">
              {credits.map((clip) => (
                <li key={clip.file}>
                  {clip.label} by {clip.author}. {clip.changes}.
                  {" "}<a className="underline" href={clip.source}>source</a>
                  {" · "}<a className="underline" href={clip.licenseUrl}>{clip.license}</a>
                </li>
              ))}
            </ul>
          </More>
          <More title="report, code and model">
            <ul className="flex flex-wrap gap-x-4">
              <li><a className="underline" href={`${repo}/blob/main/${project}/report/report.pdf`}>report (PDF)</a></li>
              <li><a className="underline" href={`${repo}/tree/main/${project}`}>experiment code</a></li>
              <li><a className="underline" href={hub}>trained ONNX models</a></li>
            </ul>
          </More>
        </div>
      </section>
    </Shell>
  );
}
