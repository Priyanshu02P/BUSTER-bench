'use client'

import { useEffect, useState } from 'react'
import { Menu, X } from 'lucide-react'
import { REPO_URL } from '@/lib/research'
import { cn } from '@/lib/utils'

const NAV = [
  { id: 'overview', label: 'Overview' },
  { id: 'findings', label: 'Findings' },
  { id: 'experiments', label: 'Experiments' },
  { id: 'methodology', label: 'Methodology' },
  { id: 'limitations', label: 'Limitations' },
  { id: 'repository', label: 'Repository' },
]

export function SiteNav() {
  const [active, setActive] = useState('overview')
  const [scrolled, setScrolled] = useState(false)
  const [open, setOpen] = useState(false)

  useEffect(() => {
    let frame = 0
    const update = () => {
      frame = 0
      setScrolled(window.scrollY > 8)
      const sections = Array.from(document.querySelectorAll<HTMLElement>('[data-nav]'))
      let current = 'overview'
      for (const section of sections) {
        if (section.getBoundingClientRect().top <= 140) current = section.dataset.nav ?? current
      }
      setActive(current)
    }
    const onScroll = () => {
      if (!frame) frame = requestAnimationFrame(update)
    }
    update()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => {
      window.removeEventListener('scroll', onScroll)
      if (frame) cancelAnimationFrame(frame)
    }
  }, [])

  return (
    <header
      className={cn(
        'sticky top-0 z-50 border-b transition-colors',
        scrolled || open ? 'border-border bg-background/95 backdrop-blur-sm' : 'border-transparent bg-background',
      )}
    >
      <nav aria-label="Primary" className="mx-auto flex max-w-7xl items-center justify-between gap-6 px-5 py-3 md:px-8">
        <a href="#overview" className="flex flex-col leading-tight" onClick={() => setOpen(false)}>
          <span className="font-serif text-lg font-semibold tracking-tight text-foreground">BUSTER-bench</span>
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-muted-foreground">Research project</span>
        </a>

        <ul className="hidden items-center gap-1 lg:flex">
          {NAV.map((item) => (
            <li key={item.id}>
              <a
                href={`#${item.id}`}
                aria-current={active === item.id ? 'true' : undefined}
                className={cn(
                  'relative block px-3 py-2 text-sm transition-colors',
                  active === item.id ? 'text-foreground' : 'text-muted-foreground hover:text-foreground',
                )}
              >
                {item.label}
                <span
                  aria-hidden="true"
                  className={cn(
                    'absolute inset-x-3 -bottom-px h-0.5 bg-teal transition-opacity',
                    active === item.id ? 'opacity-100' : 'opacity-0',
                  )}
                />
              </a>
            </li>
          ))}
          <li className="ml-3 border-l pl-4">
            <a
              href={REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="font-mono text-xs text-foreground underline decoration-border underline-offset-4 hover:decoration-teal"
            >
              GitHub ↗
            </a>
          </li>
        </ul>

        <button
          type="button"
          className="flex items-center gap-2 border px-3 py-2 text-sm lg:hidden"
          aria-expanded={open}
          aria-controls="mobile-nav"
          onClick={() => setOpen((v) => !v)}
        >
          {open ? <X className="size-4" aria-hidden="true" /> : <Menu className="size-4" aria-hidden="true" />}
          <span>{open ? 'Close' : 'Menu'}</span>
        </button>
      </nav>

      {open && (
        <div id="mobile-nav" className="border-t lg:hidden">
          <ul className="mx-auto flex max-w-7xl flex-col px-5 py-2 md:px-8">
            {NAV.map((item) => (
              <li key={item.id} className="border-b last:border-b-0">
                <a
                  href={`#${item.id}`}
                  onClick={() => setOpen(false)}
                  aria-current={active === item.id ? 'true' : undefined}
                  className={cn(
                    'flex items-center justify-between py-3 text-base',
                    active === item.id ? 'text-foreground' : 'text-muted-foreground',
                  )}
                >
                  {item.label}
                  {active === item.id && <span className="size-1.5 bg-teal" aria-hidden="true" />}
                </a>
              </li>
            ))}
            <li className="py-3">
              <a href={REPO_URL} target="_blank" rel="noopener noreferrer" className="font-mono text-sm underline underline-offset-4">
                GitHub repository ↗
              </a>
            </li>
          </ul>
        </div>
      )}
    </header>
  )
}
