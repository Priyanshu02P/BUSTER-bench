import { SectionHeading } from '@/components/section-heading'
import { FigureViewer } from '@/components/figure-viewer'
import { CHANGE_OUR_MIND, CLAIMS, FIGURES, MISTAKES, NON_CLAIMS } from '@/lib/research'

function SubHeading({ letter, children }: { letter: string; children: React.ReactNode }) {
  return (
    <h3 className="flex items-baseline gap-3 font-serif text-2xl font-semibold text-foreground">
      <span className="font-mono text-sm text-teal">{letter}</span>
      {children}
    </h3>
  )
}

export function Limitations() {
  return (
    <section id="limitations" data-nav="limitations" aria-labelledby="limitations-title" className="border-b">
      <div className="mx-auto flex max-w-7xl flex-col gap-16 px-5 py-16 md:px-8 lg:py-24">
        <SectionHeading
          id="limitations-title"
          label="Limitations & integrity"
          title="What we claim, what we do not, and what we got wrong"
          intro="Implementation mistakes are part of the record. Each one below is documented in the experiment READMEs or in instructions/03_findings_and_trust.md."
        />

        <div className="grid gap-12 lg:grid-cols-2">
          <div className="flex flex-col gap-5">
            <SubHeading letter="A">What we claim</SubHeading>
            <ul className="flex flex-col border-t">
              {CLAIMS.map((c) => (
                <li key={c} className="flex gap-3 border-b py-3 text-sm leading-relaxed text-foreground">
                  <span aria-hidden="true" className="mt-1.5 size-2 shrink-0 bg-teal" />
                  {c}
                </li>
              ))}
            </ul>
          </div>
          <div className="flex flex-col gap-5">
            <SubHeading letter="B">What we do not claim</SubHeading>
            <ul className="flex flex-col border-t">
              {NON_CLAIMS.map((c) => (
                <li key={c} className="flex gap-3 border-b py-3 text-sm leading-relaxed text-foreground">
                  <span aria-hidden="true" className="mt-1.5 size-2 shrink-0 border border-foreground" />
                  {c}
                </li>
              ))}
            </ul>
          </div>
        </div>

        <div className="flex flex-col gap-6">
          <SubHeading letter="C">Mistakes we caught</SubHeading>
          <ol className="grid border-t border-l md:grid-cols-2 lg:grid-cols-3">
            {MISTAKES.map((m) => (
              <li key={m.title} className="flex flex-col gap-2 border-b border-r p-5">
                <span className="font-mono text-xs text-amber">Exp. {m.id}</span>
                <h4 className="font-serif text-lg font-semibold leading-snug text-foreground">{m.title}</h4>
                <p className="text-sm leading-relaxed text-muted-foreground">{m.body}</p>
              </li>
            ))}
          </ol>
        </div>

        <div className="flex flex-col gap-6">
          <SubHeading letter="D">What would change our mind</SubHeading>
          <dl className="flex flex-col border-t">
            {CHANGE_OUR_MIND.map((c) => (
              <div key={c.trigger} className="grid gap-2 border-b py-4 md:grid-cols-12 md:gap-6">
                <dt className="text-sm font-medium leading-relaxed text-foreground md:col-span-5">If: {c.trigger}</dt>
                <dd className="text-sm leading-relaxed text-muted-foreground md:col-span-7">Then: {c.effect}</dd>
              </div>
            ))}
          </dl>
        </div>

        <div className="flex flex-col gap-6">
          <SubHeading letter="E">Result fragility</SubHeading>
          <p className="max-w-3xl leading-relaxed text-muted-foreground">
            Two sources of fragility sit under the headline numbers. Serving precision changes which mentions a model
            predicts far more than it changes F1, and RoBERTa&apos;s seed-to-seed spread is largest in exactly the
            50-to-100-document range where the crossover with the LLM sits.
          </p>
          <div className="grid gap-10 lg:grid-cols-2">
            <FigureViewer figure={FIGURES.ladder11a} variant="full" />
            <FigureViewer figure={FIGURES.variance51a} variant="full" />
          </div>
        </div>
      </div>
    </section>
  )
}
