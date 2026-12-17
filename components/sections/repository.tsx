import { SectionHeading } from '@/components/section-heading'
import { DocLink } from '@/components/doc-link'
import { DOCS, REPO_URL, tree } from '@/lib/research'

export function Repository() {
  return (
    <section id="repository" data-nav="repository" aria-labelledby="repository-title">
      <div className="mx-auto flex max-w-7xl flex-col gap-12 px-5 py-16 md:px-8 lg:py-24">
        <SectionHeading
          id="repository-title"
          label="Repository"
          title="Code, notebooks and documentation"
          intro="The Markdown documentation lives in the repository rather than on this site, so each link opens the rendered file on GitHub. Experiment READMEs, pre-registrations and result JSON sit under notebooks/."
        />

        <div className="grid gap-10 lg:grid-cols-12">
          <div className="flex flex-col gap-4 border-t pt-5 lg:col-span-4">
            <p className="font-mono text-xs uppercase tracking-wider text-muted-foreground">Source</p>
            <a
              href={REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="font-serif text-2xl font-semibold text-foreground underline decoration-border underline-offset-4 hover:decoration-teal"
            >
              Priyanshu02P/BUSTER-bench ↗
            </a>
            <ul className="flex flex-col gap-2 text-sm">
              <li>
                <a href={tree('notebooks')} target="_blank" rel="noopener noreferrer" className="font-mono text-teal underline-offset-4 hover:underline">
                  notebooks/ ↗
                </a>
                <span className="text-muted-foreground"> · one folder per experiment</span>
              </li>
              <li>
                <a href={tree('utils')} target="_blank" rel="noopener noreferrer" className="font-mono text-teal underline-offset-4 hover:underline">
                  utils/ ↗
                </a>
                <span className="text-muted-foreground"> · evaluator, metrics, workers</span>
              </li>
            </ul>
          </div>

          <ul className="grid border-t border-l sm:grid-cols-2 lg:col-span-8 lg:grid-cols-3">
            {DOCS.map((d) => (
              <DocLink key={d.path} {...d} />
            ))}
          </ul>
        </div>
      </div>
    </section>
  )
}
