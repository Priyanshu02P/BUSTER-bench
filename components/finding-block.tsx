import { FigureViewer } from '@/components/figure-viewer'
import { VerdictBadge } from '@/components/badges'
import type { Finding } from '@/lib/research'

export function FindingBlock({ finding, index }: { finding: Finding; index: number }) {
  return (
    <li className="grid gap-8 border-b py-10 lg:grid-cols-12 lg:gap-10">
      <div className="flex flex-col gap-3 lg:col-span-2">
        <span className="font-mono text-xs text-muted-foreground">F{String(index).padStart(2, '0')}</span>
        <div className="flex flex-wrap gap-1.5">
          {finding.ids.map((id) => (
            <a
              key={id}
              href={`#exp-${id}`}
              className="border bg-plate px-2 py-0.5 font-mono text-xs text-foreground hover:border-teal"
            >
              {id}
            </a>
          ))}
        </div>
      </div>

      <div className="flex flex-col gap-5 lg:col-span-6">
        <VerdictBadge value={finding.verdict} label={finding.verdictLabel} />
        <h3 className="text-balance font-serif text-2xl font-semibold leading-snug text-foreground">{finding.headline}</h3>
        <p className="leading-relaxed text-muted-foreground">{finding.explanation}</p>
        <p className="border-l-2 border-teal pl-4 font-mono text-sm leading-relaxed text-foreground">{finding.result}</p>
        <dl className="grid gap-5 sm:grid-cols-2">
          <div className="flex flex-col gap-1.5">
            <dt className="font-mono text-[11px] uppercase tracking-wider text-muted-foreground">Interpretation</dt>
            <dd className="text-sm leading-relaxed text-foreground">{finding.interpretation}</dd>
          </div>
          <div className="flex flex-col gap-1.5">
            <dt className="font-mono text-[11px] uppercase tracking-wider text-amber">Does not establish</dt>
            <dd className="text-sm leading-relaxed text-foreground">{finding.notEstablished}</dd>
          </div>
        </dl>
      </div>

      <div className="lg:col-span-4">
        <FigureViewer figure={finding.figure} />
      </div>
    </li>
  )
}
