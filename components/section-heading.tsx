import { cn } from '@/lib/utils'

export function SectionHeading({
  label,
  title,
  intro,
  inverted = false,
  id,
}: {
  label: string
  title: string
  intro?: React.ReactNode
  inverted?: boolean
  id?: string
}) {
  return (
    <div className="grid gap-6 lg:grid-cols-12">
      <p
        className={cn(
          'font-mono text-xs uppercase tracking-[0.2em] lg:col-span-3 lg:pt-3',
          inverted ? 'text-amber' : 'text-teal',
        )}
      >
        {label}
      </p>
      <div className="flex flex-col gap-4 lg:col-span-9">
        <h2
          id={id}
          className={cn(
            'max-w-3xl text-balance font-serif text-3xl font-semibold leading-tight tracking-tight md:text-4xl',
            inverted ? 'text-ink-foreground' : 'text-foreground',
          )}
        >
          {title}
        </h2>
        {intro && (
          <div className={cn('max-w-2xl text-pretty leading-relaxed', inverted ? 'text-ink-muted' : 'text-muted-foreground')}>
            {intro}
          </div>
        )}
      </div>
    </div>
  )
}
