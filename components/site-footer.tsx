import { LAST_UPDATED, REPO_URL, blob } from '@/lib/research'

export function SiteFooter() {
  return (
    <footer className="bg-ink text-ink-foreground">
      <div className="mx-auto flex max-w-7xl flex-col gap-6 px-5 py-10 md:flex-row md:items-end md:justify-between md:px-8">
        <div className="flex flex-col gap-1">
          <p className="font-serif text-xl font-semibold">BUSTER-bench</p>
          <p className="text-sm text-ink-muted">NLP · entity-role extraction · encoder vs prompted LLM</p>
        </div>
        <ul className="flex flex-wrap gap-x-6 gap-y-2 font-mono text-xs">
          <li>
            <a href={REPO_URL} target="_blank" rel="noopener noreferrer" className="underline underline-offset-4 hover:text-amber">
              GitHub repository ↗
            </a>
          </li>
          <li>
            <a href={blob('docs/01_research_summary.md')} target="_blank" rel="noopener noreferrer" className="underline underline-offset-4 hover:text-amber">
              Documentation ↗
            </a>
          </li>
          <li className="text-ink-muted">Docs last updated {LAST_UPDATED}</li>
        </ul>
      </div>
    </footer>
  )
}
