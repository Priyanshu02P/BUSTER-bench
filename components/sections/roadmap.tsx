import { SectionHeading } from '@/components/section-heading'
import { ROADMAP, blob, type RoadmapStatus } from '@/lib/research'
import { cn } from '@/lib/utils'

const COLUMNS: { status: RoadmapStatus; label: string; marker: string }[] = [
  { status: 'next', label: 'Next (recommended)', marker: 'bg-amber' },
  { status: 'planned', label: 'Planned', marker: 'border border-foreground' },
  { status: 'blocked', label: 'Blocked', marker: 'border border-dashed border-muted-foreground' },
  { status: 'done', label: 'Completed', marker: 'bg-teal' },
]

export function Roadmap() {
  return (
    <section id="roadmap" data-nav="limitations" aria-labelledby="roadmap-title" className="border-b bg-plate/60">
      <div className="mx-auto flex max-w-7xl flex-col gap-12 px-5 py-16 md:px-8 lg:py-24">
        <SectionHeading
          id="roadmap-title"
          label="Roadmap"
          title="Future work, in the order the roadmap recommends"
          intro={
            <>
              From{' '}
              <a href={blob('instructions/05_roadmap.md')} target="_blank" rel="noopener noreferrer" className="text-teal underline underline-offset-4">
                instructions/05_roadmap.md
              </a>
              . Nothing below &quot;Completed&quot; has been run. Highlighted items are the three that decide the most open
              questions.
            </>
          }
        />

        <div className="grid gap-8 md:grid-cols-2 lg:grid-cols-4">
          {COLUMNS.map((col) => {
            const items = ROADMAP.filter((r) => r.status === col.status)
            return (
              <div key={col.status} className="flex flex-col gap-4">
                <h3 className="flex items-center gap-2 border-b pb-3 font-mono text-xs uppercase tracking-wider text-foreground">
                  <span aria-hidden="true" className={cn('size-2.5', col.marker)} />
                  {col.label}
                  <span className="text-muted-foreground">{items.length}</span>
                </h3>
                <ul className="flex flex-col gap-3">
                  {items.map((item) => (
                    <li
                      key={item.title}
                      className={cn(
                        'flex flex-col gap-2 border bg-background p-4',
                        item.highlight && 'border-foreground',
                        col.status === 'done' && 'text-muted-foreground',
                      )}
                    >
                      {item.highlight && (
                        <span className="font-mono text-[10px] uppercase tracking-wider text-amber">Priority</span>
                      )}
                      <span className={cn('font-serif text-base font-semibold leading-snug', col.status !== 'done' && 'text-foreground')}>
                        {item.title}
                      </span>
                      <span className="text-sm leading-relaxed text-muted-foreground">{item.detail}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )
          })}
        </div>
      </div>
    </section>
  )
}
