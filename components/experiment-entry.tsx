import { ChevronDown } from 'lucide-react'
import { FigureViewer } from '@/components/figure-viewer'
import { LoraMemoryChart } from '@/components/lora-memory-chart'
import { RegistrationBadge, VerdictBadge } from '@/components/badges'
import { blob, type Experiment } from '@/lib/research'

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5">
      <dt className="font-mono text-[11px] uppercase tracking-wider text-muted-foreground">{label}</dt>
      <dd className="text-sm leading-relaxed text-foreground">{children}</dd>
    </div>
  )
}

export function ExperimentEntry({ experiment: e }: { experiment: Experiment }) {
  return (
    <li id={`exp-${e.id}`} className="scroll-mt-24 border-b bg-background">
      <details className="group">
        <summary className="grid cursor-pointer list-none gap-4 px-4 py-5 hover:bg-plate md:grid-cols-12 md:items-center md:px-6 [&::-webkit-details-marker]:hidden">
          <span className="font-mono text-lg font-medium text-foreground md:col-span-1">{e.id}</span>
          <span className="flex flex-col gap-1 md:col-span-6">
            <span className="font-mono text-[11px] uppercase tracking-wider text-muted-foreground">{e.thread}</span>
            <span className="font-serif text-lg font-semibold leading-snug text-foreground">{e.title}</span>
          </span>
          <span className="flex flex-wrap items-center gap-1.5 md:col-span-4">
            {e.verdicts.map((v) => (
              <VerdictBadge key={v.hypothesis} value={v.value} prefix={v.hypothesis} />
            ))}
          </span>
          <span className="flex items-center gap-2 text-sm text-muted-foreground md:col-span-1 md:justify-end">
            <span className="md:sr-only">Details</span>
            <ChevronDown className="size-4 transition-transform group-open:rotate-180" aria-hidden="true" />
          </span>
        </summary>

        <div className="grid gap-10 border-t px-4 py-8 md:px-6 lg:grid-cols-12">
          <dl className="flex flex-col gap-6 lg:col-span-6">
            <Field label="Hypothesis and rule">{e.hypothesis}</Field>
            <div className="flex flex-wrap gap-2">
              <span className="inline-flex items-center border px-2 py-1 font-mono text-[11px] uppercase tracking-wider text-foreground">
                {e.status}
              </span>
              <RegistrationBadge value={e.registration} />
            </div>
            <Field label="Pre-registration">{e.registrationNote}</Field>
            <Field label="Setup">{e.setup}</Field>
            <div className="grid gap-6 sm:grid-cols-2">
              <Field label="Sample">{e.sample}</Field>
              <Field label="Compared">{e.compared}</Field>
            </div>
            <Field label="Main result">{e.result}</Field>
            <Field label="Confidence interval (95%)">
              <span className="font-mono">{e.ci ?? 'Not available'}</span>
            </Field>
            {e.verdicts.some((v) => v.note) && (
              <Field label="Verdict notes">
                <ul className="flex flex-col gap-1">
                  {e.verdicts
                    .filter((v) => v.note)
                    .map((v) => (
                      <li key={v.hypothesis}>
                        <span className="font-mono">{v.hypothesis}</span>: {v.note}
                      </li>
                    ))}
                </ul>
              </Field>
            )}
            <a
              href={blob(e.docPath)}
              target="_blank"
              rel="noopener noreferrer"
              className="self-start font-mono text-sm text-teal underline underline-offset-4"
            >
              {e.docPath} ↗
            </a>
          </dl>

          <div className="flex flex-col gap-8 lg:col-span-6">
            {e.customChart === 'lora-memory' && <LoraMemoryChart />}
            {e.figures.map((f) => (
              <FigureViewer key={f.src} figure={f} variant="full" />
            ))}
            {e.figures.length === 0 && !e.customChart && (
              <p className="border border-dashed p-6 text-sm text-muted-foreground">No figure available for this experiment.</p>
            )}
          </div>
        </div>
      </details>
    </li>
  )
}
