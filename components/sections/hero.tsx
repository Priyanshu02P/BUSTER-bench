import { CrossoverPlot } from '@/components/crossover-plot'
import { LAST_UPDATED, REPO_URL } from '@/lib/research'

const META = [
  { k: 'Domain', v: 'NLP · entity-role extraction from M&A press releases' },
  { k: 'Status', v: '11 of 12 experiment notebooks run; 1.2 attempted, no result' },
  { k: 'Docs updated', v: LAST_UPDATED },
]

export function Hero() {
  return (
    <section id="overview" data-nav="overview" aria-labelledby="hero-title" className="border-b">
      <div className="mx-auto grid max-w-7xl gap-12 px-5 pb-16 pt-12 md:px-8 md:pt-20 lg:grid-cols-12 lg:gap-10 lg:pb-24">
        <div className="flex flex-col gap-8 lg:col-span-7">
          <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-teal">
            Research investigation / NLP / Entity-role extraction
          </p>
          <h1
            id="hero-title"
            className="text-balance font-serif text-4xl font-semibold leading-[1.08] tracking-tight text-foreground md:text-6xl"
          >
            When does a fine-tuned encoder beat a prompted LLM, and what limits each of them?
          </h1>
          <p className="max-w-2xl text-pretty text-lg leading-relaxed text-muted-foreground">
            BUSTER asks a system to find the buyer, the acquired company, the seller and their advisors in M&amp;A press
            releases. This project compares RoBERTa-base, trained on labelled documents, with few-shot Qwen2.5 models
            under one frozen evaluator, and tests pre-registered explanations for the gap with paired confidence
            intervals.
          </p>

          <dl className="grid gap-x-8 gap-y-4 border-t pt-6 sm:grid-cols-3">
            {META.map((m) => (
              <div key={m.k} className="flex flex-col gap-1">
                <dt className="font-mono text-[11px] uppercase tracking-wider text-muted-foreground">{m.k}</dt>
                <dd className="text-sm leading-relaxed text-foreground">{m.v}</dd>
              </div>
            ))}
          </dl>

          <div className="flex flex-wrap items-center gap-3">
            <a href="#findings" className="bg-ink px-5 py-3 text-sm font-medium text-ink-foreground hover:bg-foreground">
              Read the findings
            </a>
            <a href="#experiments" className="border border-foreground px-5 py-3 text-sm font-medium text-foreground hover:bg-foreground/5">
              Explore experiments
            </a>
            <a
              href={REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="px-2 py-3 font-mono text-sm text-foreground underline decoration-border underline-offset-4 hover:decoration-teal"
            >
              Priyanshu02P/BUSTER-bench ↗
            </a>
          </div>
        </div>

        <aside aria-label="Headline result" className="bg-ink p-6 md:p-8 lg:col-span-5 lg:self-start">
          <CrossoverPlot />
        </aside>
      </div>
    </section>
  )
}
