# Happy New Year — cinematic fireworks with Tiny Clips

A 12-second original fireworks animation made using GPT-6.3 Astra persistent reasoning and a procedural Python particle renderer, followed by real-recording sound design and an editable Tiny Clips Studio 3 timeline.

This is the project behind Rory Preddy's [LinkedIn article](https://www.linkedin.com/pulse/from-new-years-idea-fireworks-tiny-clips-rory-preddy--6dnff/). Thanks to James Montemagno for [Tiny Clips](https://tinyclips.app/).

## Quick start: exact editable project

1. Obtain the original media (not committed to this source-only repo): the silent MP4 and the 29 WAVs listed in [media-checksums.json](docs/media-checksums.json). Rory retains a complete portable project archive.
2. Copy the media next to the manifest in the tinyclips folder, then open `Happy New Year - Individual Explosion Edits.tinyclips` in Tiny Clips Studio 3.
3. The timeline has one silent 1920×1080 video (360 frames at 30 fps), 28 separately editable explosion cuts and a residual audio bed. No zooms. Adjust a cut and export in Studio.

Large media is kept out of Git history. This repository contains the original renderer, project manifest and cue metadata; the silent MP4 and 29 WAVs are deliberately omitted. The renderer can recreate the silent animation; the exact editable audio cuts and residual bed require the original assets. Verify the media with [SHA-256 checksums](docs/media-checksums.json).

## Build the silent animation

Install Python and FFmpeg, then the tested Python dependencies:

```sh
python -m pip install -r requirements.txt
python new_year_repaired.py Happy-New-Year-Silent-1080p.mp4 --preview 0 60 135 195 240 300 359
python new_year_repaired.py Happy-New-Year-Silent-1080p.mp4
```

The renderer writes MP4V; convert to H.264 if needed:
```sh
ffmpeg -i Happy-New-Year-Silent-1080p.mp4 -c:v libx264 -pix_fmt yuv420p -an Happy-New-Year-H264.mp4
```
Font availability and encoder versions can change regenerated pixels. Use the original silent source and WAVs for exact reproduction.

## Sound design
- [Cue sheet](docs/Explosion-Cue-Sheet.csv): 28 picture-aligned explosion markers.
- [Recording cues](docs/Fireworks-real-recording-cues.json): attacks selected in the original recordings.
- [Reconstruction report](docs/Reconstruction-Report.json): source cuts and the residual bed.

The 28 source-derived clips plus residual reconstruct the **decoded audio of the approved final MP4** sample-for-sample (48 kHz stereo PCM at unity gain; verified against 576,000 sample frames). The residual contains remaining effects and tails, not an isolated ambience stem. The actual overlaps are intentional and show as three audio lanes. The original finished MP4 and source raw recordings are not required to open this edit.

## Audio credits
Three actual field recordings released into the public domain by their respective authors (see each file's license):
- Stephan — [Fireworks.ogg](https://commons.wikimedia.org/wiki/File:Fireworks.ogg), neighborhood celebration.
- Stephan — [Fireworks_piece.ogg](https://commons.wikimedia.org/wiki/File:Fireworks_piece.ogg), fireworks in Düsseldorf.
- ezwa — [Fireworks_in_distance_5.ogg](https://commons.wikimedia.org/wiki/File:Fireworks_in_distance_5.ogg), distant Belgian countryside fireworks.

The raw recordings can be retrieved via the linked pages; the cue files document the edits; the exact edited WAVs are retained separately. No music soundtrack is used.

No API secrets, request logs or unrelated files are included. No software license has been selected for the project source.
