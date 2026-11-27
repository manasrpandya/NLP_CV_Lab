import { Shell } from "@/components/shell";
import { Demo } from "@/components/table-extraction/demo";
import { Results } from "@/components/table-extraction/results";
import { More } from "@/components/ui/tip";

export const metadata = { title: "table detection & extraction / nlp & cv lab" };

const code = "https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/12-table-extraction";
const report = "https://github.com/manasrpandya/NLP_CV_Lab/blob/main/projects/12-table-extraction/report/report.pdf";
const detection = "https://huggingface.co/Xenova/table-transformer-detection";
const structure = "https://huggingface.co/Xenova/table-transformer-structure-recognition";

export default function Page() {
  return (
    <Shell slug="table-extraction">
      <p className="-mt-4 mb-8 max-w-2xl text-sm leading-relaxed">
        turn a document photo into an editable table right in your browser.
      </p>
      <Demo />
      <Results />
      <section className="mt-12 max-w-2xl">
        <h2 className="mb-3 font-serif text-xl">details</h2>
        <div className="border-t border-line">
          <More title="how does it read a table?">
            <p>first it finds the table on the page. then it finds rows and columns in the crop and reads the text
              in each cell with Tesseract. amber outlines mark cells that extend across multiple rows or columns.</p>
          </More>
          <More title="where does it fall short?">
            <p>ruled lines need connected borders. faint text, a skewed page, and closely spaced rows can trip up
              either method. the text reader uses english. check signs, decimal points, and merged headings before exporting.</p>
          </More>
          <More title="what do the downloads contain?">
            <p>CSV puts a merged cell’s text in its top-left slot. JSON keeps the cell’s row and column spans and
              box coordinates in the original image. both include your edits.</p>
          </More>
          <More title="report, code and models">
            <p>
              <a className="underline" href={report}>report</a>{" · "}
              <a className="underline" href={code}>code</a>{" · "}
              <a className="underline" href={detection}>table finder</a>{" · "}
              <a className="underline" href={structure}>grid reader</a>
            </p>
          </More>
        </div>
      </section>
    </Shell>
  );
}
