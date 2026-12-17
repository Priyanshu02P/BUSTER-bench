import { blob } from '@/lib/research'

export function DocLink({ title, path, description }: { title: string; path: string; description: string }) {
  return (
    <li className="border-b border-r">
      <a
        href={blob(path)}
        target="_blank"
        rel="noopener noreferrer"
        className="group flex h-full flex-col gap-2 p-5 transition-colors hover:bg-plate"
      >
        <span className="font-serif text-lg font-semibold text-foreground group-hover:underline group-hover:underline-offset-4">
          {title} <span aria-hidden="true">↗</span>
        </span>
        <span className="text-sm leading-relaxed text-muted-foreground">{description}</span>
        <span className="mt-auto break-all font-mono text-[11px] text-muted-foreground">{path}</span>
      </a>
    </li>
  )
}
