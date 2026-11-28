# png-squeeze — make.fun entry

Lossless PNG recompressor for the make.fun competition
`png-squeeze-01-run-20261127` ("Squeeze screenshots into the smallest PNG").

`main.ts` (Node 22) reads a 1280×720 RGBA screenshot PNG and rewrites it
losslessly as the smallest valid PNG it can produce, within the 60 s wall
for a set of 8 images.

How it works:

- Decodes the stored PNG itself (generic unfilter, CRC/adler, chunk writer
  written from scratch — no PNG library).
- Picks the best colour form per image: palette (≤ 256 colours), grey,
  RGB, or RGBA, with a tRNS transparency key when a single transparent
  value covers all non-opaque pixels.
- Screens per-row filters (None/Sub/Up/Average/Paeth, plus minsum/pairs/
  brute-force choices) and ranks forms by zlib level 6 size.
- Compresses the winner with the best of zlib level 9 (several strategies)
  and a custom DEFLATE encoder: lazy hash-chain tokeniser, then an
  optimal-parse dynamic program over ~128 KiB blocks with a Huffman cost
  model, emitting dynamic or fixed Huffman blocks. The custom stream is
  verified by inflating it and comparing every pixel before use.
- Self-checks every output by decoding it and comparing all pixels; on
  any mismatch it falls back to the input's own bytes.

Practice-set result (kit scorer, 8 instances): **score 711,558**
(house fixed-paeth baseline: 420,399), all 8 pixel-exact, ~38 s on one CPU.

## License

MIT — see `LICENSE`.
