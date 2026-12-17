import { SectionHeading } from '@/components/section-heading'

const PIPELINE = [
  { k: 'Data', v: 'BUSTER fold split; FOLD 4 for tuning only, FOLD 5 for final scores' },
  { k: 'Systems', v: 'RoBERTa BIO tagger · Qwen2.5 prompted (Format A / B / C)' },
  { k: 'Post-processing', v: 'Label propagation, span matching to the text' },
  { k: 'Frozen evaluator', v: 'v1.0.0 · exact, unique, partial protocols' },
  { k: 'Paired bootstrap', v: 'Shared document draws, seed 13' },
  { k: 'Verdict', v: 'Against the pre-registered rule, three-valued' },
]

const BLOCKS = [
  {
    t: 'Research design',
    b: 'Ten hypothesis threads, each asking one question about the encoder-LLM gap: size, format, pipeline, context, metric, data size, cost and fine-tuning. Each experiment writes its hypothesis, systems, metrics and pass/fail rule to workspace/prereg/ before the run; three were exploratory or had their prereg written at run time, and are labelled as such.',
  },
  {
    t: 'Dataset',
    b: 'expertai/BUSTER: English M&A press releases from SEC EDGAR, six roles (buying, acquired and selling company; generic consultant, legal consultant, annual revenue). Folds 1-3: 2,270 training documents; fold 4: 755 validation; fold 5: 754 test documents with 4,163 mentions. LLM runs use a fixed 100-document test sample (542 mentions).',
  },
  {
    t: 'Preprocessing',
    b: 'RoBERTa reads 512-token windows overlapping by 128 tokens. LLM prompts use 500-word chunks with 100 words of overlap. Few-shot examples are chosen to cover all roles.',
  },
  {
    t: 'Models',
    b: 'RoBERTa-base as the encoder. Qwen2.5-Instruct at 3B, 7B and 14B with greedy decoding; 1.5B for the LoRA attempt. GLiNER as a span detector in 2.1 and 3.1.',
  },
  {
    t: 'Training and fine-tuning',
    b: 'RoBERTa: 5 epochs, learning rate 3e-5, batch 16, best epoch by validation loss, seeds 13, 21 and 42, on nested subsets of 25 to 2,270 documents. LoRA (1.2): r = 16, alpha = 32 on Qwen2.5-1.5B; attempted, no result.',
  },
  {
    t: 'Candidate and label generation',
    b: 'Output formats: A asks for (text, label) pairs and propagates labels; B numbers candidate spans and asks for a role or NONE; C copies the text with inline role tags. Candidates come from gold (diagnostic upper bound only) or from a frozen GLiNER detector. Silver- or pseudo-label training experiments are outside the scope of the completed work.',
  },
  {
    t: 'Evaluation',
    b: 'Typed exact micro-F1 is the primary metric. Secondary protocols: unique (one per distinct string) and partial overlap; deal-level metrics (D1, tuple F1) come from deal_metric 1.0.0 in 4.2. A five-way error breakdown separates correct, wrong-role, boundary, missed and spurious.',
  },
  {
    t: 'Statistical testing',
    b: 'Paired document bootstrap, 1,000 resamples (20,000 for 4.1/4.2), one shared seed. 4.1 corrects 165 contrasts with Benjamini-Hochberg at q = 0.05. Rank agreement uses Kendall tau-b.',
  },
  {
    t: 'Experimental controls',
    b: 'Gold-vs-gold evaluator self-test in every notebook; noise arms; random-text controls; oracle bounds and kill-switches; detector frozen on fold 4 before any fold 5 run; fixed hyper-parameters across training sizes.',
  },
]

export function Methodology() {
  return (
    <section id="methodology" data-nav="methodology" aria-labelledby="methodology-title" className="border-b bg-ink">
      <div className="mx-auto flex max-w-7xl flex-col gap-14 px-5 py-16 md:px-8 lg:py-24">
        <SectionHeading
          id="methodology-title"
          inverted
          label="Methodology"
          title="One evaluator, one document sample, one decision rule per question"
          intro="Every result on this page passes through the same pipeline. Changing a single stage at a time is what makes the paired comparisons meaningful."
        />

        <ol className="grid gap-px bg-ink-muted/25 sm:grid-cols-2 lg:grid-cols-6" aria-label="Evaluation pipeline">
          {PIPELINE.map((s, i) => (
            <li key={s.k} className="flex flex-col gap-2 bg-ink p-4">
              <span className="font-mono text-[11px] text-amber">
                {String(i + 1).padStart(2, '0')} {i < PIPELINE.length - 1 && <span aria-hidden="true">→</span>}
              </span>
              <span className="font-serif text-lg font-semibold text-ink-foreground">{s.k}</span>
              <span className="text-xs leading-relaxed text-ink-muted">{s.v}</span>
            </li>
          ))}
        </ol>

        <dl className="grid gap-x-10 gap-y-10 md:grid-cols-2 lg:grid-cols-3">
          {BLOCKS.map((b) => (
            <div key={b.t} className="flex flex-col gap-3 border-t border-ink-muted/30 pt-5">
              <dt className="font-serif text-xl font-semibold text-ink-foreground">{b.t}</dt>
              <dd className="text-sm leading-relaxed text-ink-muted">{b.b}</dd>
            </div>
          ))}
        </dl>
      </div>
    </section>
  )
}
