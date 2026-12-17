import { RegistrationBadge, VerdictBadge } from '@/components/badges'
import { EVIDENCE } from '@/lib/research'

export function EvidenceTable() {
  return (
    <div className="overflow-x-auto border bg-background" tabIndex={0} role="region" aria-label="Experiment evidence table, scrollable">
      <table className="w-full min-w-[860px] border-collapse text-left text-sm">
        <caption className="sr-only">Effect estimates, 95% confidence intervals, registration status and verdicts by experiment</caption>
        <thead>
          <tr className="border-b bg-plate">
            {['Exp.', 'Hypothesis', 'n', 'Effect estimate', '95% CI', 'Registration', 'Verdict'].map((h) => (
              <th key={h} scope="col" className="px-4 py-3 font-mono text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {EVIDENCE.map((r) => (
            <tr key={`${r.id}-${r.effect}`} className="border-b last:border-b-0">
              <th scope="row" className="px-4 py-3 font-mono font-medium text-foreground">
                <a href={`#exp-${r.id}`} className="hover:text-teal hover:underline">
                  {r.id}
                </a>
              </th>
              <td className="px-4 py-3 font-mono text-xs text-muted-foreground">{r.hypothesis}</td>
              <td className="px-4 py-3 text-muted-foreground">{r.n}</td>
              <td className="px-4 py-3 text-foreground">{r.effect}</td>
              <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-foreground">{r.ci}</td>
              <td className="px-4 py-3">
                <RegistrationBadge value={r.registration} />
              </td>
              <td className="px-4 py-3">
                <VerdictBadge value={r.verdict} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
