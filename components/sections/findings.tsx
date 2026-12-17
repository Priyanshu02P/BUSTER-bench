import { SectionHeading } from '@/components/section-heading'
import { FindingBlock } from '@/components/finding-block'
import { VerdictLegend } from '@/components/badges'
import { FINDINGS } from '@/lib/research'

export function Findings() {
  return (
    <section id="findings" data-nav="findings" aria-labelledby="findings-title" className="border-b">
      <div className="mx-auto flex max-w-7xl flex-col gap-12 px-5 py-16 md:px-8 lg:py-24">
        <SectionHeading
          id="findings-title"
          label="Findings"
          title="Nine findings, including the ones that did not work"
          intro={
            <div className="flex flex-col gap-4">
              <p>
                Verdicts are three-valued, as defined in the pre-registrations: supported, not supported or undecided.
                Each finding states what it does not establish. Intervals are 95% paired document bootstraps.
              </p>
              <VerdictLegend />
            </div>
          }
        />
        <ol className="flex flex-col border-t">
          {FINDINGS.map((f, i) => (
            <FindingBlock key={f.headline} finding={f} index={i + 1} />
          ))}
        </ol>
      </div>
    </section>
  )
}
