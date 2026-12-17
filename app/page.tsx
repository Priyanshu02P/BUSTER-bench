import { SiteNav } from '@/components/site-nav'
import { BackToTop } from '@/components/back-to-top'
import { Hero } from '@/components/sections/hero'
import { Summary } from '@/components/sections/summary'
import { Findings } from '@/components/sections/findings'
import { Experiments } from '@/components/sections/experiments'
import { Evidence } from '@/components/sections/evidence'
import { Methodology } from '@/components/sections/methodology'
import { Limitations } from '@/components/sections/limitations'
import { Roadmap } from '@/components/sections/roadmap'
import { Repository } from '@/components/sections/repository'
import { SiteFooter } from '@/components/site-footer'

export default function Page() {
  return (
    <>
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-[60] focus:bg-ink focus:px-3 focus:py-2 focus:text-ink-foreground"
      >
        Skip to content
      </a>
      <SiteNav />
      <main id="main">
        <Hero />
        <Summary />
        <Findings />
        <Experiments />
        <Evidence />
        <Methodology />
        <Limitations />
        <Roadmap />
        <Repository />
      </main>
      <SiteFooter />
      <BackToTop />
    </>
  )
}
