import { SectionHeading } from '@/components/section-heading'
import { FigureViewer } from '@/components/figure-viewer'
import { EvidenceTable } from '@/components/evidence-table'
import { FIGURES } from '@/lib/research'

const TESTS = [
  {
    title: 'Paired bootstrap on the same documents',
    body: 'Every comparison scores both systems on the same resampled documents (1,000 draws; 20,000 for 4.1/4.2; one shared seed). The interval is for the difference itself, so document difficulty cancels out instead of widening the error bars.',
  },
  {
    title: 'A frozen evaluator',
    body: 'utils/evaluator.py v1.0.0 was never edited after the start. Every notebook first checks that gold scored against itself gives 1.0, so a score change cannot come from a changed scorer.',
  },
  {
    title: 'Negative controls',
    body: 'Arms designed to show no effect: an identical fp16 rerun as a noise floor (1.1a), random length-matched text against retrieved context (3.1), and gold-oracle bounds that stop a run when even a perfect hint could not pass (3.3).',
  },
  {
    title: 'Three-valued verdicts',
    body: 'Rules are written before the run. "Supported" and "not supported" need the interval to clear the threshold; when it straddles the threshold the verdict is "undecided", not rounded to a win or a loss.',
  },
]

export function Evidence() {
  return (
    <section id="evidence" data-nav="experiments" aria-labelledby="evidence-title" className="border-b">
      <div className="mx-auto flex max-w-7xl flex-col gap-14 px-5 py-16 md:px-8 lg:py-24">
        <SectionHeading
          id="evidence-title"
          label="Evidence"
          title="Statistical rigor: the intervals behind every verdict"
          intro="The three figures below carry the main argument. Read each interval against zero: where it crosses, the repository says so."
        />

        <div className="grid gap-10 lg:grid-cols-2">
          <FigureViewer figure={FIGURES.crossover51b} variant="full" />
          <FigureViewer figure={FIGURES.bump41} variant="full" />
        </div>
        <FigureViewer figure={FIGURES.oracle14} variant="full" className="lg:mx-auto lg:w-4/5" />

        <div className="flex flex-col gap-4">
          <h3 className="font-serif text-2xl font-semibold text-foreground">Experiment evidence table</h3>
          <EvidenceTable />
        </div>

        <div className="flex flex-col gap-6">
          <h3 className="font-serif text-2xl font-semibold text-foreground">How we tested</h3>
          <ul className="grid border-t border-l md:grid-cols-2 lg:grid-cols-4">
            {TESTS.map((t) => (
              <li key={t.title} className="flex flex-col gap-3 border-b border-r p-5">
                <h4 className="font-serif text-lg font-semibold leading-snug text-foreground">{t.title}</h4>
                <p className="text-sm leading-relaxed text-muted-foreground">{t.body}</p>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </section>
  )
}
