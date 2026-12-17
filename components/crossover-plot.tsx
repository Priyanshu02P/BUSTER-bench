import { CROSSOVER } from '@/lib/research'

const MIN = -30
const MAX = 55
const pos = (v: number) => `${((v - MIN) / (MAX - MIN)) * 100}%`
const fmt = (v: number) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(1)}`

export function CrossoverPlot() {
  return (
    <figure className="flex flex-col gap-5">
      <figcaption className="flex flex-col gap-1">
        <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-amber">Exp. 5.1b · paired, 100 docs</span>
        <span className="font-serif text-xl leading-snug text-ink-foreground">
          RoBERTa minus 5-shot LLM, by number of training documents
        </span>
      </figcaption>

      <div role="table" aria-label="RoBERTa minus 5-shot LLM typed F1 difference with 95% intervals by training size" className="flex flex-col">
        <div role="row" className="sr-only">
          <span role="columnheader">Training documents</span>
          <span role="columnheader">Difference in F1 points</span>
          <span role="columnheader">95% interval</span>
        </div>
        {CROSSOVER.map((row) => {
          const positive = row.lo > 0
          return (
            <div role="row" key={row.n} className="grid grid-cols-[3.5rem_1fr_6.5rem] items-center gap-3 py-1.5">
              <span role="cell" className="text-right font-mono text-xs text-ink-muted">
                {row.n.toLocaleString('en-US')}
              </span>
              <span role="cell" className="relative block h-5" aria-label={`${fmt(row.est)} points`}>
                <span aria-hidden="true" className="absolute inset-y-0 w-px bg-ink-muted/50" style={{ left: pos(0) }} />
                <span
                  aria-hidden="true"
                  className={`absolute top-1/2 h-0.5 -translate-y-1/2 ${positive ? 'bg-teal' : 'bg-amber'}`}
                  style={{ left: pos(row.lo), width: `calc(${pos(row.hi)} - ${pos(row.lo)})` }}
                />
                <span
                  aria-hidden="true"
                  className={`absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 ${positive ? 'bg-teal' : 'bg-amber'}`}
                  style={{ left: pos(row.est) }}
                />
              </span>
              <span role="cell" className="font-mono text-xs text-ink-foreground">
                {fmt(row.est)}
                <span className="sr-only">
                  {' '}
                  95% interval {fmt(row.lo)} to {fmt(row.hi)}
                </span>
                <span aria-hidden="true" className="block text-[10px] text-ink-muted">
                  [{fmt(row.lo)}, {fmt(row.hi)}]
                </span>
              </span>
            </div>
          )
        })}
        <div aria-hidden="true" className="grid grid-cols-[3.5rem_1fr_6.5rem] gap-3 pt-2">
          <span />
          <span className="relative block h-4 border-t border-ink-muted/40 font-mono text-[10px] text-ink-muted">
            {[-20, 0, 20, 40].map((t) => (
              <span key={t} className="absolute top-1 -translate-x-1/2" style={{ left: pos(t) }}>
                {t}
              </span>
            ))}
          </span>
          <span />
        </div>
      </div>

      <p className="text-sm leading-relaxed text-ink-muted">
        Typed-F1 points, 95% paired bootstrap intervals, seed mean. LLM ahead below zero (amber), RoBERTa ahead above.
        The crossover sits between 50 and 100 documents, where seed variance is highest.
      </p>
    </figure>
  )
}
