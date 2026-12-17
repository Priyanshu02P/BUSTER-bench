'use client'

import { useMemo, useState } from 'react'
import { ExperimentEntry } from '@/components/experiment-entry'
import { EXPERIMENTS, type Experiment } from '@/lib/research'
import { cn } from '@/lib/utils'

type FilterId = 'all' | 'positive' | 'negative' | 'inconclusive' | 'exploratory' | 'registered'

const FILTERS: { id: FilterId; label: string; test: (e: Experiment) => boolean }[] = [
  { id: 'all', label: 'All experiments', test: () => true },
  { id: 'positive', label: 'Positive', test: (e) => e.verdicts.some((v) => v.value === 'supported') },
  { id: 'negative', label: 'Negative', test: (e) => e.verdicts.some((v) => v.value === 'not-supported') },
  {
    id: 'inconclusive',
    label: 'Inconclusive',
    test: (e) => e.verdicts.some((v) => v.value === 'undecided' || v.value === 'no-result'),
  },
  { id: 'exploratory', label: 'Exploratory', test: (e) => e.registration === 'exploratory' },
  { id: 'registered', label: 'Pre-registered', test: (e) => e.registration === 'registered' },
]

const sorted = [...EXPERIMENTS].sort((a, b) => a.id.localeCompare(b.id, 'en', { numeric: true }))

export function ExperimentExplorer() {
  const [filter, setFilter] = useState<FilterId>('all')
  const active = FILTERS.find((f) => f.id === filter) ?? FILTERS[0]
  const visible = useMemo(() => sorted.filter(active.test), [active])

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-3">
        <div role="group" aria-label="Filter experiments" className="flex flex-wrap gap-2">
          {FILTERS.map((f) => {
            const count = sorted.filter(f.test).length
            const selected = f.id === filter
            return (
              <button
                key={f.id}
                type="button"
                aria-pressed={selected}
                onClick={() => setFilter(f.id)}
                className={cn(
                  'flex items-center gap-2 border px-3 py-1.5 text-sm transition-colors',
                  selected
                    ? 'border-ink bg-ink text-ink-foreground'
                    : 'border-border bg-background text-foreground hover:border-foreground',
                )}
              >
                {f.label}
                <span className={cn('font-mono text-xs', selected ? 'text-ink-muted' : 'text-muted-foreground')}>{count}</span>
              </button>
            )
          })}
        </div>
        <p className="text-xs leading-relaxed text-muted-foreground" aria-live="polite">
          Showing {visible.length} of {sorted.length}. Experiments with several hypotheses appear under every verdict they
          received. &quot;Positive&quot; means at least one hypothesis was supported.
        </p>
      </div>

      <ul className="flex flex-col border-t">
        {visible.map((e) => (
          <ExperimentEntry key={e.id} experiment={e} />
        ))}
      </ul>
    </div>
  )
}
