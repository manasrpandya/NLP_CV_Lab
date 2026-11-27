import { Shell } from "@/components/shell";
import { Demo } from "@/components/image-captioning/demo";
import { Results } from "@/components/image-captioning/results";
import { More } from "@/components/ui/tip";

export const metadata = { title: "image caption generation / nlp & cv lab" };

const github = "https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/01-image-captioning";
const report = "https://github.com/manasrpandya/NLP_CV_Lab/blob/main/projects/01-image-captioning/report/report.pdf";
const hub = "https://huggingface.co/manasrpandya/flickr-cap-onnx";

export default function Page() {
  return (
    <Shell slug="image-captioning">
      <p className="-mt-4 mb-8 max-w-2xl leading-relaxed">
        turn a photo into a caption and tap a word to see which parts of the picture got attention, right in your browser.
      </p>
      <Demo />
      <Results />
      <section className="mt-12 max-w-2xl border-t border-line">
        <More title="how does the model write?">
          <p>the image encoder divides the photo into a grid. the text decoder reads the grid and adds one word at a time.</p>
        </More>
        <More title="what do the bright patches mean?">
          <p>the map averages the attention weights in the decoder’s last layer. it shows where that layer read more
            strongly while predicting a word. it can also be bright on a background or spread over several objects.</p>
        </More>
        <More title="where does it fall short?">
          <p>the model can name the wrong object or activity, especially in pictures unlike the training photos. the
            creative setting can make those errors more varied.</p>
        </More>
        <More title="report, code and model">
          <p>
            <a className="underline" href={report}>report</a>{" · "}
            <a className="underline" href={github}>code</a>{" · "}
            <a className="underline" href={hub}>model</a>
          </p>
          <p>dog photo by Omnii from <a className="underline" href="https://commons.wikimedia.org/wiki/File:Dogrunning.jpg">Wikimedia Commons</a>.
            cat, coffee and astronaut photos from <a className="underline" href="https://scikit-image.org/docs/stable/api/skimage.data.html">scikit-image</a>.
            cat by stefan van der walt, coffee by rachel michetti, astronaut by NASA.</p>
        </More>
      </section>
    </Shell>
  );
}
