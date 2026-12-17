import { FACTS, READING_PATHS } from '@/lib/research'

export function Summary() {
  return (
    <section id="summary" data-nav="overview" aria-labelledby="summary-title" className="border-b">
      <div className="mx-auto flex max-w-7xl flex-col gap-14 px-5 py-16 md:px-8 lg:py-24">
        <div className="grid gap-6 lg:grid-cols-12">
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-teal lg:col-span-3 lg:pt-3">60-second summary</p>
          <h2 id="summary-title" className="sr-only">
            60-second summary
          </h2>
          <ol className="grid border-t border-l sm:grid-cols-3 lg:col-span-9">
            {READING_PATHS.map((p) => (
              <li key={p.n} className="border-b border-r">
                <a href={p.href} className="group flex h-full flex-col gap-3 p-5 transition-colors hover:bg-plate md:p-6">
                  <span className="font-mono text-xs text-muted-foreground">
                    {p.n} — {p.time.toUpperCase()}
                  </span>
                  <span className="font-serif text-xl font-semibold leading-snug text-foreground">{p.title}</span>
                  <span className="text-sm leading-relaxed text-muted-foreground">{p.body}</span>
                  <span className="mt-auto font-mono text-xs text-teal group-hover:underline">Go →</span>
                </a>
              </li>
            ))}
          </ol>
        </div>

        <div id="summary-takeaway" className="grid gap-6 lg:grid-cols-12">
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground lg:col-span-3 lg:pt-2">
            The answer so far
          </p>
          <div className="flex flex-col gap-5 lg:col-span-9">
            <p className="max-w-3xl text-pretty font-serif text-2xl leading-snug text-foreground md:text-3xl">
              With all 2,270 training documents, RoBERTa-base leads few-shot Qwen2.5 by 43 to 46 typed-F1 points, and
              a bigger LLM barely moves it. The LLM is ahead only below 50 to 100 labelled documents.
            </p>
            <p className="max-w-2xl leading-relaxed text-muted-foreground">
              The gap is mostly a precision problem, partly built into the pipeline: copying a label to every occurrence
              of a name caps even a perfect LLM at 0.483. The scoring protocol can reverse the order of systems, and
              the fine-tuned-LLM comparison (1.2) has not produced a result yet.
            </p>
          </div>
        </div>

        <div className="flex flex-col gap-4">
          <h3 className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">Research facts</h3>
          <dl className="grid border-t border-l sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
            {FACTS.map((f) => (
              <div key={f.label} className="flex flex-col gap-1.5 border-b border-r p-4">
                <dt className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">{f.label}</dt>
                <dd className="flex flex-col gap-1">
                  <span className="font-serif text-lg font-semibold leading-tight text-foreground">{f.value}</span>
                  {f.detail && <span className="text-xs leading-relaxed text-muted-foreground">{f.detail}</span>}
                </dd>
              </div>
            ))}
          </dl>
        </div>

        <div className="grid gap-6 border-l-2 border-amber bg-plate p-6 lg:grid-cols-12">
          <h3 className="font-mono text-xs uppercase tracking-[0.2em] text-foreground lg:col-span-3">Current research direction</h3>
          <div className="flex flex-col gap-2 lg:col-span-9">
            <p className="leading-relaxed text-foreground">
              The roadmap prioritises CPU-only checks on saved runs before any new GPU work: score full-data RoBERTa at
              deal level, a paired fp16-versus-NF4 check for the context experiments, and fixing the 1.2 notebook so the
              LoRA comparison can finally produce a result.
            </p>
            <a href="#roadmap" className="font-mono text-xs text-teal underline-offset-4 hover:underline">
              See the roadmap →
            </a>
          </div>
        </div>
      </div>
    </section>
  )
}
