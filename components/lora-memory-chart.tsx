const SCALE = 16
const T4_GIB = 14.9
const pct = (v: number) => `${(v / SCALE) * 100}%`

export function LoraMemoryChart() {
  return (
    <figure className="flex flex-col gap-4 border bg-plate p-4 md:p-5">
      <figcaption className="flex flex-col gap-1">
        <span className="font-mono text-[11px] uppercase tracking-wider text-muted-foreground">
          Exp. 1.2 · GPU 0 memory, model-parallel micro-batch 1
        </span>
        <span className="font-serif text-lg font-semibold text-foreground">The smoke test never saw the longest sequence</span>
      </figcaption>

      <div className="flex flex-col gap-5">
        <div className="flex flex-col gap-1.5">
          <div className="flex items-baseline justify-between gap-3 text-sm">
            <span className="text-foreground">
              Smoke test · <span className="font-mono">1,835</span> tokens
            </span>
            <span className="font-mono text-xs text-teal">passed · 11.2 GiB peak</span>
          </div>
          <div className="relative h-5 bg-background" aria-hidden="true">
            <div className="absolute inset-y-0 left-0 bg-teal" style={{ width: pct(11.2) }} />
            <div className="absolute inset-y-[-4px] w-px bg-foreground" style={{ left: pct(T4_GIB) }} />
          </div>
        </div>

        <div className="flex flex-col gap-1.5">
          <div className="flex items-baseline justify-between gap-3 text-sm">
            <span className="text-foreground">
              Full run · <span className="font-mono">2,549</span> tokens
            </span>
            <span className="font-mono text-xs text-foreground">OOM · 14.02 + 1.44 GiB requested</span>
          </div>
          <div className="relative h-5 bg-background" aria-hidden="true">
            <div className="absolute inset-y-0 left-0 bg-foreground" style={{ width: pct(14.02) }} />
            <div
              className="absolute inset-y-0 border border-dashed border-foreground bg-amber/60"
              style={{ left: pct(14.02), width: pct(1.44) }}
            />
            <div className="absolute inset-y-[-4px] w-px bg-foreground" style={{ left: pct(T4_GIB) }} />
          </div>
        </div>

        <div className="relative h-4 font-mono text-[10px] text-muted-foreground" aria-hidden="true">
          {[0, 4, 8, 12, 16].map((t) => (
            <span key={t} className="absolute -translate-x-1/2" style={{ left: pct(t) }}>
              {t}
            </span>
          ))}
        </div>
      </div>

      <p className="text-xs leading-relaxed text-muted-foreground">
        GiB. Values from notebooks/1_2/README.md: smoke-test probe peak and the <span className="font-mono">oom.json</span>{' '}
        message (&quot;Tried to allocate 1.44 GiB … 14.02 GiB is allocated&quot;; 122 MiB free). The 1.44 GiB request matches
        the fp32 logits tensor of 2,549 tokens × 151,936 vocabulary entries. Vertical line: a T4&apos;s nominal 16 GB
        (≈14.9 GiB), drawn for reference only; usable memory is lower.
      </p>
    </figure>
  )
}
