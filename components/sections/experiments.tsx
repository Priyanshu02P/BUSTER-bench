import { SectionHeading } from '@/components/section-heading'
import { ExperimentExplorer } from '@/components/experiment-explorer'

export function Experiments() {
  return (
    <section id="experiments" data-nav="experiments" aria-labelledby="experiments-title" className="border-b bg-plate/60">
      <div className="mx-auto flex max-w-7xl flex-col gap-12 px-5 py-16 md:px-8 lg:py-24">
        <SectionHeading
          id="experiments-title"
          label="Experiment explorer"
          title="Every experiment, by hypothesis ID"
          intro="Filter by verdict or by pre-registration status. Open an entry for its setup, sample, interval, figures and the notebook README that documents it."
        />
        <ExperimentExplorer />
      </div>
    </section>
  )
}
