import { REGISTRATION_LABEL, VERDICT_LABEL, type Registration, type VerdictValue } from '@/lib/research'
import { cn } from '@/lib/utils'

const MARKER: Record<VerdictValue, string> = {
  supported: 'bg-teal',
  'not-supported': 'bg-foreground',
  undecided: 'bg-amber',
  'no-result': 'border border-dashed border-muted-foreground bg-transparent',
}

export function VerdictBadge({
  value,
  label,
  prefix,
  inverted = false,
}: {
  value: VerdictValue
  label?: string
  prefix?: string
  inverted?: boolean
}) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-2 border px-2 py-1 font-mono text-[11px] uppercase tracking-wider',
        inverted ? 'border-ink-muted/40 text-ink-foreground' : 'border-border bg-background text-foreground',
      )}
    >
      <span
        aria-hidden="true"
        className={cn('size-2.5 shrink-0', MARKER[value], inverted && value === 'not-supported' && 'bg-ink-foreground')}
      />
      {prefix && <span className={inverted ? 'text-ink-muted' : 'text-muted-foreground'}>{prefix}</span>}
      {label ?? VERDICT_LABEL[value]}
    </span>
  )
}

export function RegistrationBadge({ value }: { value: Registration }) {
  return (
    <span
      className={cn(
        'inline-flex items-center border px-2 py-1 font-mono text-[11px] uppercase tracking-wider',
        value === 'registered' && 'border-teal/50 text-teal',
        value === 'run-time' && 'border-amber text-foreground',
        value === 'exploratory' && 'border-dashed border-muted-foreground text-muted-foreground',
      )}
    >
      {REGISTRATION_LABEL[value]}
    </span>
  )
}

export function VerdictLegend() {
  const items: VerdictValue[] = ['supported', 'not-supported', 'undecided', 'no-result']
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-2 text-sm text-muted-foreground" aria-label="Verdict legend">
      {items.map((v) => (
        <li key={v} className="flex items-center gap-2">
          <span aria-hidden="true" className={cn('size-2.5', MARKER[v])} />
          {VERDICT_LABEL[v]}
        </li>
      ))}
    </ul>
  )
}
