import type { Metadata, Viewport } from 'next'
import { Inter, JetBrains_Mono, Source_Serif_4 } from 'next/font/google'
import './globals.css'

const serif = Source_Serif_4({ subsets: ['latin'], variable: '--font-source-serif', display: 'swap' })
const sans = Inter({ subsets: ['latin'], variable: '--font-inter', display: 'swap' })
const mono = JetBrains_Mono({ subsets: ['latin'], variable: '--font-jetbrains', display: 'swap' })

export const metadata: Metadata = {
  title: 'BUSTER-bench · When does a fine-tuned encoder beat a prompted LLM?',
  description:
    'A pre-registered study of entity-role extraction on BUSTER M&A press releases: RoBERTa-base against few-shot Qwen2.5, with paired bootstrap intervals, a frozen evaluator and an honest record of negative and inconclusive results.',
  keywords: ['BUSTER', 'entity extraction', 'NER', 'RoBERTa', 'Qwen2.5', 'LLM evaluation', 'pre-registration', 'NLP'],
  openGraph: {
    title: 'BUSTER-bench · Encoder vs prompted LLM on entity-role extraction',
    description: 'Research question, methods, results with confidence intervals, and limitations.',
    type: 'website',
  },
}

export const viewport: Viewport = {
  themeColor: '#F5F3EE',
  width: 'device-width',
  initialScale: 1,
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${serif.variable} ${sans.variable} ${mono.variable} bg-background`}>
      <body className="font-sans antialiased">{children}</body>
    </html>
  )
}
