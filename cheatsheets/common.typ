// CS 203 cheatsheet helpers. Palette matches slides/iitgn-modern.css.
// Dependency-free: compile with `typst compile --root . cheatsheets/<file>.typ`.

#let palette = (
  ink: rgb("#1f2a37"),
  muted: rgb("#5b6b7c"),
  line: rgb("#d5dde6"),
  navy: rgb("#1e3a5f"),
  blue: rgb("#2e5a8f"),
  red: rgb("#d4483d"),
  teal: rgb("#23867b"),
  amber: rgb("#b7791f"),
  green: rgb("#2f855a"),
  purple: rgb("#6b46c1"),
)

// Course parts — same colours as the slide thread map.
#let part-color = (data: palette.teal, models: palette.amber, eng: palette.red)

#let soft(color, amount: 90%) = color.lighten(amount)

// Call once at the top of every sheet.
#let setup(week: none, topic: none, body) = {
  set page(
    paper: "a4",
    margin: (top: 9mm, bottom: 10mm, x: 10mm),
    footer: context [
      #set text(size: 7pt, fill: palette.muted)
      #grid(columns: (1fr, auto),
        [CS 203 · Software Tools & Techniques for AI · IIT Gandhinagar · Week #week · #topic],
        [page #counter(page).display() / #counter(page).final().first()])
    ],
  )
  set text(font: ("IBM Plex Sans", "Helvetica Neue"), size: 9.6pt, fill: palette.ink)
  set par(leading: 0.5em, justify: false)
  set list(indent: 6pt, body-indent: 4pt, spacing: 3.2pt)
  set enum(indent: 6pt, body-indent: 4pt, spacing: 3.2pt)
  show raw: set text(font: "IBM Plex Mono", size: 8.4pt)
  show raw.where(block: true): it => block(
    width: 100%, fill: rgb("#f3f5f8"), inset: (x: 6pt, y: 5pt), radius: 3pt,
    stroke: 0.4pt + palette.line, it)
  show raw.where(block: false): it => box(fill: rgb("#eef1f5"), inset: (x: 2pt), outset: (y: 1.5pt), radius: 2pt, it)
  show math.equation: set text(font: "New Computer Modern Math")
  set table(stroke: 0.4pt + palette.line, inset: (x: 4pt, y: 3pt))
  show table.cell.where(y: 0): set text(weight: "bold", fill: palette.navy)
  body
}

// Title block. `part` is "data", "models" or "eng".
#let sheet-title(week, title, subtitle: none, part: "data") = [
  #block(width: 100%, inset: (bottom: 4pt))[
    #text(size: 8.5pt, weight: "bold", tracking: 0.8pt, fill: part-color.at(part))[CS 203 · WEEK #week CHEATSHEET]
    #linebreak()
    #text(size: 18pt, weight: "bold", fill: palette.navy)[#title]
    #if subtitle != none { linebreak(); text(size: 9.5pt, fill: palette.muted, subtitle) }
  ]
  #line(length: 100%, stroke: 1.2pt + part-color.at(part))
  #v(4pt)
]

#let section-title(title, accent: palette.navy) = block(width: 100%, inset: (top: 2pt, bottom: 2pt))[
  #text(size: 11pt, weight: "bold", fill: accent)[#title]
]

#let card(title: none, accent: palette.navy, fill: white, inset: 6pt, body) = block(
  width: 100%, breakable: false, fill: fill,
  stroke: (left: 2.2pt + accent, top: 0.45pt + palette.line, right: 0.45pt + palette.line, bottom: 0.45pt + palette.line),
  radius: 3pt, inset: inset,
)[
  #if title != none { text(size: 10pt, weight: "bold", fill: accent, title); v(2pt) }
  #body
]

// The one-sentence idea of the week.
#let banner(body, accent: palette.red) = block(
  width: 100%, fill: soft(accent, amount: 92%), stroke: 0.7pt + accent, radius: 4pt, inset: (x: 7pt, y: 5pt),
)[#align(center, text(size: 10.3pt, weight: "bold", fill: palette.ink, body))]

#let tag(body, color: palette.navy) = box(fill: color, radius: 8pt, inset: (x: 4.5pt, y: 1.2pt))[
  #text(size: 7.6pt, weight: "bold", fill: white, body)]

#let pitfall(body) = [#text(weight: "bold", fill: palette.red)[✗] #body]
#let check(body) = [#text(weight: "bold", fill: palette.green)[✓] #body]
#let tiny-note(body) = text(size: 8pt, fill: palette.muted, body)

// Two-column command/API table: rows of (command, meaning).
#let cmd-table(..rows, cols: (auto, 1fr)) = table(columns: cols, ..rows.pos().flatten())
