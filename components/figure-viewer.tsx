'use client'

import { useRef, useState } from 'react'
import { Maximize2, X } from 'lucide-react'
import type { Figure } from '@/lib/research'
import { cn } from '@/lib/utils'

export function FigureViewer({
  figure,
  variant = 'thumb',
  showCaption = true,
  className,
}: {
  figure: Figure
  variant?: 'thumb' | 'full'
  showCaption?: boolean
  className?: string
}) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const [failed, setFailed] = useState(false)
  const fileName = figure.src.split('/').pop()

  const open = () => dialogRef.current?.showModal()
  const close = () => dialogRef.current?.close()

  return (
    <figure className={cn('flex flex-col gap-3', className)}>
      {failed ? (
        <div
          className="flex items-center justify-center border border-dashed bg-plate p-6 text-center text-sm text-muted-foreground"
          style={{ aspectRatio: `${figure.width} / ${figure.height}` }}
        >
          Figure {fileName} could not be loaded.
        </div>
      ) : (
        <button
          type="button"
          onClick={open}
          className="group relative block w-full border bg-plate p-2 text-left transition-colors hover:border-teal md:p-3"
          aria-label={`Expand figure: ${figure.alt}`}
        >
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={figure.src}
            alt={figure.alt}
            width={figure.width}
            height={figure.height}
            loading="lazy"
            decoding="async"
            onError={() => setFailed(true)}
            className={cn('h-auto w-full', variant === 'thumb' && 'max-h-64 object-contain')}
          />
          <span className="absolute right-2 top-2 flex items-center gap-1 border bg-background px-1.5 py-1 font-mono text-[10px] uppercase tracking-wider text-foreground opacity-80 group-hover:opacity-100">
            <Maximize2 className="size-3" aria-hidden="true" />
            Expand
          </span>
        </button>
      )}
      {showCaption && (
        <figcaption className="text-sm leading-relaxed text-muted-foreground">
          <span className="mr-2 font-mono text-xs text-foreground">Fig. {figure.experiment}</span>
          {figure.caption}
        </figcaption>
      )}

      <dialog
        ref={dialogRef}
        aria-label={figure.alt}
        onClick={(e) => {
          if (e.target === dialogRef.current) close()
        }}
        className="m-auto max-h-[92vh] w-[min(1200px,94vw)] max-w-none border-0 bg-background p-0 text-foreground"
      >
        <div className="flex items-center justify-between gap-4 border-b px-4 py-3">
          <p className="font-mono text-xs text-muted-foreground">
            Experiment {figure.experiment} · {fileName}
          </p>
          <div className="flex items-center gap-3">
            <a
              href={figure.src}
              target="_blank"
              rel="noopener noreferrer"
              className="font-mono text-xs underline underline-offset-4"
            >
              Open file ↗
            </a>
            <button type="button" onClick={close} className="flex items-center gap-1 border px-2 py-1 text-sm" autoFocus>
              <X className="size-4" aria-hidden="true" />
              Close
            </button>
          </div>
        </div>
        <div className="bg-plate p-4">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={figure.src}
            alt={figure.alt}
            width={figure.width}
            height={figure.height}
            className="mx-auto h-auto max-h-[70vh] w-full object-contain"
          />
        </div>
        <p className="border-t px-4 py-3 text-sm leading-relaxed text-muted-foreground">{figure.caption}</p>
      </dialog>
    </figure>
  )
}
