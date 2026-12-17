# Changelog

## 0.8.0 Early Access (2026-12-17)

**Scenes baked again can look different from 0.7.0.** This version corrects how liquid keeps its volume and
how moving obstacles push smoke and liquid. Bakes you already have stay as they are, and a bake already
started continues with its old behaviour. If a shot is finished, keep its bake.

Scenes with more than one domain
- Collections (Domain): a domain can take its Flow objects, and its Obstacle and Guide objects, from a
  collection, so several domains in one scene no longer share every source. Empty uses the whole scene,
  as before.

Smoke and fire
- A moving obstacle now pushes smoke at its full speed (it was half, as in Blender, so much of the smoke
  it met vanished into it). Scenes with moving obstacles look different when baked again.
- High Quality: Vorticity adds curls instead of grain in fast smoke, and a CFL Number below 4 no longer
  makes the smoke grainier. Scenes with Vorticity 0 and CFL Number 4 or more are unchanged.
  The new *Smooth Curls* switch (Domain > Settings, under Vorticity, on by default) turns this off for
  smoke that should break into round, billowing puffs as before.

- A Combustion bake that is stopped and continued rebuilds its flame from the temperature, as an unbroken
  bake does. Found and fixed by Jackson Hayes ([jacksonhvisuals](https://github.com/jacksonhvisuals)) in
  their [fork of OpenBillow](https://github.com/jacksonhvisuals/openbillow-public). Thank you.

Liquid
- High Quality viscosity is much faster: a honey pour that took 44 minutes now takes about 4.
- Fill Air Pockets (Liquid > Mesh): fills closed air bubbles inside the liquid mesh up to a chosen size.
  Off by default.
- Remove Small Islands (Liquid > Mesh): loose pieces of liquid smaller than this many simulation cells
  are deleted once per frame, so a stray drop that breaks off a pour does not fall and land as a lone blob.
  Off by default.
- Wet Surface (Obstacle): leaves a thin tinted film where the liquid has been, draining away over a set
  time (the coating on a swirled wine glass). Render only; Bake Wet Surfaces packs it so any frame
  renders on its own. Presets can carry it.
- Pouring and splashing keep their volume. A moving obstacle now pushes the liquid at its full speed
  (it was half, as in Blender, so a tilted bottle swallowed part of its contents), and spray that lands
  settles into the pool instead of being filled up into extra liquid. Liquid scenes look different from
  0.7.0 when baked again.
- Fractions no longer drains a glass or bottle into its own walls.

General
- Offline install: the README named a folder the installed add-on does not read. It now gives the right
  one, and the panel shows it while Online Access is off.

## 0.7.0 Early Access (2026-12-12)

Smoke and fire
- A smoke or fire source smaller than a grid cell always emits. Before, it could sit between the cell
  centres and the bake came out empty.
- A source that never adds anything is named when the bake ends, instead of a plain "done".
- Diffusion fire writes a `soot` grid, and the Candle look glows from it. Re-bake older Diffusion bakes
  to get it. Presets that rely on it need this version; older versions refuse them.
- Candle: cooled soot above the flame no longer shows as a bright thread.
- Ink: a smoke domain can simulate drops of ink in water, in up to eight colours that mix.
  Ink particles leave through open domain sides.
- Turbulence: a domain setting that adds swirling detail to smoke, with size, speed and detail.
- Combustion: Spread lets the flame travel into unlit fuel, Burnt Smoke makes smoke where fuel has
  burned, and Ignite Core lights a flow from its middle (fireballs).
- Fuel Texture makes a flow's fuel patchy, so the base of a fire breaks up.
- Fuel looks for burning Methanol, Ethanol, Isopropyl / Acetone and Kerosene / Gasoline.
- A gas flow can burn on the surface of a baked liquid (spilled fuel), with a spreading fire front.
- Live preview: smoke, fire and liquid play in the viewport at low resolution and follow your edits.

Liquid
- Thin Film: a new mode for puddles a few millimetres thick, which spread, bead and dry up.
- Liquid Colour: flows of different colours mix in the liquid and on its surface.
- Relax evens out particle spacing, for smoother surfaces on thick liquids.
- Thrown liquid falls as one body, and an inflow that touches an obstacle keeps its speed.
- The volume correction now holds the volume of the visible surface.
- The liquid surface is shaded smooth.
- The Splash base preset no longer uses Fast mode, which flattened the splash.

General
- Real-World Units (domain Settings panel, off by default): smoke buoyancy becomes a multiple of
  gravity per unit of heat or density, and liquid thickness a kinematic viscosity in m²/s (water
  0.000001, honey about 0.005), so a scene keeps its look when the domain is resized. Off keeps
  Blender's behaviour, where the same values rise slower or flow thicker in a bigger domain.
- Liquid fills the whole domain box: the one-cell wall layer now sits just outside it, so water placed
  against a closed side no longer loses that layer (a dam column at 64 cells kept 90-95 % of its
  volume, now 100-107 %). New bakes only; re-bake older liquid bakes to get it.
- Wall Contact now works with the Fast (Union) mesher too: the surface reaches walls and glass
  instead of rounding off in front of them. Older Union bakes keep their look.
- Liquid bakes about 2x faster on the GPU (dam at 128: 82 to 39 ms per frame): the pressure solver's
  multigrid rebuild runs on the GPU and no longer forces a graph recapture every substep.

## 0.6.2 Early Access (2026-12-05)

- Any preset that is not one of the free base presets (Scene Pack presets, or a file copied into the
  base folder) is marked "(unlicensed)" in the Presets menu, and applying one shows a notice, when this
  computer has no activated licence key. The preset still applies and nothing is sent anywhere.
- Liquid: Fast (ST-FLIP) mode with a Step Size setting (default 16); the Splash preset uses it.
- Liquid secondary particles: a Max Particles budget (default 10M, the particles with least life left
  go first); per-frame particle files are deleted once merged.
- Disk: an estimate in the domain panel before a bake (red when it won't fit), a projection during
  the bake, and a pause with a checkpoint before the cache drive fills.
- Write Particles (PLY) is now off by default.
- The cache plays on time when the bake starts after frame 1.
- Volume motion blur uses the right velocity units and follows the domain time scale (it was 24x
  too long).
- Liquid bakes on cloud GPU machines with a CPU quota no longer run 5-70x slower (one BLAS thread).
- The Oil Fire base preset was re-authored: taller domain, more flame detail.

## 0.6.1 Early Access (2026-11-23)

- Keyframes (or drivers) on a flow's strength are now followed: gas flows key Density, Temperature,
  Flame Rate and Initial Velocity (Source, Normal, Initial X/Y/Z); liquid inflows key Initial Velocity,
  so a jet can ramp up, fade or pulse. Older bakes read as constant.
- Liquid secondary particles (spray, foam, bubbles): the emitted count no longer drops to zero at
  small timesteps or slow motion. Scenes with these particles get more of them than before;
  Sparkling Water-style presets may need their Trapped Air Sampling lowered.
- The VRAM estimate allows for the larger Multiple-sampling particle buffers.
- Command line: `--device managed` runs a bake in managed GPU memory (a bake that runs out of
  VRAM on a farm worker now reruns once that way and resumes).

- Imported particles (and any USD/Alembic cache in the bake folder) now reload when a bake
  finishes. Before, a scene opened before its first bake kept empty spray, foam and bubbles
  until the file was reopened.
- Import Particles: spray, foam and bubbles now show up in Cycles renders. The imported point
  clouds used to render empty because their material was lost when the cache was read; each
  one now gets an "OpenBillow Look" modifier that sets the material and has a Radius Scale.
  New default looks: clear bubbles, opaque white foam, water-like spray.
- Smoke and fire flows now honour Initial Velocity (Source, Normal and Initial X/Y/Z), as in
  Blender: the flow pushes the gas out at that speed. The Flow panel shows the settings for
  gas domains too. Presets that already set an initial velocity (Heavy Smoke, Explosion) now
  use it.
- Liquid with the APIC method keeps its motion below the surface. APIC used to wipe the
  velocity deeper than the particle band every step, so swirls and sloshing died away. FLIP
  is unchanged.
- New liquid mesh setting Final Smoothing: smooths the finished surface, removing the small
  pits and ripples (orange peel) that the other smoothing settings cannot reach. 0 (the
  default) keeps the old look.
- New liquid viscosity setting Calm Walls: thick liquid (honey, syrup) resting in a jar or
  glass no longer creeps up the walls. Off (the default) keeps the old result.

## 0.6.0 Early Access (2026-11-14)

- Presets come as Scene Packs (gas, fire, liquid). Download / Update Presets fetches the
  packs your licence key includes, each into its own folder, and Preferences lists them.
  A pack your key no longer includes is removed on the next download. Works with the
  current and the upcoming preset server.

- Updates and premium preset downloads are now signed: the add-on checks an Ed25519
  signature from the publisher's offline key and refuses an update or preset index that is
  unsigned or does not match, with a message saying so. Requires the matching server update.

- High Quality liquid mesh: a thin film of liquid spreading over a floor no longer
  disappears (it showed as a pool that vanished and left strips along the walls). Splashes
  and thick liquid look the same; re-bake to see the change.

- New liquid mesh option **Wall Contact** (Final and High Quality generators, off by
  default): the liquid surface meets walls and obstacles instead of stopping just short of
  them, which showed as a seam along glass. Existing scenes, bakes and presets are unchanged.

- Liquid domains are now closed boxes, as in Blender: switching Domain Type to Liquid ticks
  all six Border Collisions (Gas clears them). Before, a liquid domain was open on every
  side, so liquid drained through the floor and an Inflow never filled a pool. Liquid
  domains saved with an older version keep their open sides; tick Border Collisions or set
  the Domain Type again.

- Viscosity in High Quality now uses a solve that converges. Viscous liquids baked in High
  Quality will look different from earlier versions: thick liquids can fold and coil, and
  they can bake about 3x slower (measured at strength 1). Classic still matches Blender.

- Flow emit ranges now match the *Start* and *End* frames: a flow no longer starts one substep
  early or stops one substep early. At one substep per frame a burst now emits one frame later
  than before, so check the timing of any burst tuned on an earlier version.

- Secondary particles: if the final merge into `particles_snd.usdc` fails, the bake now ends as
  done with a warning and Resume retries only the merge. The merge no longer needs memory for
  the whole sequence. New CLI option `--snd-drop-frames` deletes the per-frame files after a
  successful merge.

## 0.5.4 Early Access (2026-11-05)

- A small set of base presets now ships inside the add-on, so there is something to start from
  without downloading anything.
- New *Copy Diagnostics* and *Report a Bug* buttons: copy your version, GPU and settings to the
  clipboard and open the bug-report form.

## 0.5.3 Early Access (2026-11-03)

- New liquid setting *Sampling* (spray, foam and bubbles; High Quality): *Multiple* tries
  eight spots per cell, so particles follow the splash smoothly instead of in cell-sized
  blocks. The sampling rates are scaled down automatically, so the particle count stays about
  the same as with Single. *Single* matches Blender; Classic always uses it.
- New liquid setting *Thin Walls* (spray, foam and bubbles; High Quality): checks the path of
  each particle so fast ones no longer jump through thin obstacles. *Auto* checks in steps of
  half a cell (only fast particles cost extra), *Fixed Steps* matches Mantaflow, *Off* matches
  Blender. Classic quality always uses Off.
- New preference *Device*: *Auto* (default), *GPU* or *CPU*. Auto bakes on the graphics
  card; when the bake doesn't fit in free graphics memory it keeps the card and pages the
  grids through system RAM (about 2x slower, still 30x+ faster than the CPU; Linux for now),
  and uses the CPU only without a usable card (or on Windows), instead of refusing the bake.
  The domain panel shows which one Auto will use. The command line takes
  `--device auto|cpu|cuda:0`; the bake log and status.json record the mode.

## 0.5.2 Early Access (2026-11-03)

Quality modes and a better liquid surface.

- New domain setting *Quality*: *Classic* (Blender's method, unchanged) or *High Quality*
  (default for new domains). Smoke: advection-reflection, more swirl and fine detail
  (about 1.7x time per step, about 10% more memory). Liquid: ghost-fluid free surface,
  a more coherent splash sheet and fewer stray drops.
- Liquid *Surface Tension* (N/m, water 0.072; High Quality only). Rounds drops and calms
  pools; bakes are slower because the time step is capped.
- Liquid Mesh Generator *High Quality* (default): anisotropic particle kernels (Yu and
  Turk), flatter surfaces and thin sheets; a still tank meshes at its true depth.
  *Final* and *Fast* remain.
- Licence activation: enter your key and email, accept the Licence and Terms of Service (links and a checkbox in Preferences) and press Activate. Presets download and support requests need an activated key. A key allows 5 new computers in any 12 months; only a one-way hash of your system ID is sent.
- Bake file schema 14. Older bakes and command-line runs keep Classic and Final.
- Combustion fire model and the Campfire and Explosion presets (preset pack 0.2.0).

## 0.5.1 Early Access (2026-11-01)

Windows fixes, update button, clearer tooltips.

- VDB `velocity` is now cell-centred metres per second (was raw staggered solver units), so Blender volume motion blur works; README documents it and the normalised `temperature`.
- Windows: the bake no longer fails when Blender has a file open. Replacing `status.json`,
  the VDB frames and the USD file waits and retries for up to 8 seconds instead of raising
  a permission error. `status.json` is informational and never stops a bake.
- Windows: the "is another bake running?" check no longer terminates the process that owns
  a stale `bake.lock` (`os.kill(pid, 0)` kills on Windows).
- Detect GPU without Warp installed now says so and offers *Install GPU Engine* instead of
  showing a Python error.
- Support: tickets include the last 20 Blender warnings and errors (checkbox, on by default),
  shown in the preview first.
- Cache and Cache Root fields accept `//` blend-relative paths without Blender's warning.
- Liquid: the Volume holds its first and last frame outside the baked range (no more
  "Cannot find 'phi' grid"), is hidden with the eye icon instead of the greyed-out monitor
  icon, and the Volume to Mesh link is repaired if the Volume was deleted and recreated.
- New: *Refresh VDB on Bake* reloads the baked files when a bake ends.
- Faster Bake/Resume start on heavy scenes: the result objects are left out of the many
  frame evaluations the export does (a few seconds saved on a 250-frame liquid scene).
- New: Preferences > Updates (check, download with checksum, install; free during early access).
- Every setting, dropdown option and button has a one-sentence plain-language tooltip.

## 0.5.0 Early Access (2026-10-30)

Secondary particles for liquids: spray, foam and bubbles.

- Solver: Mantaflow's secondary-particle step (wave crest, trapped air and energy
  potentials, sampling, life, bubble buoyancy and drag), once per frame like Blender.
  Matches a Blender bake exactly when replayed on Blender's own grids (counts, types,
  positions, velocities, life, all 60 frames of the dam scene). Optional finer
  particle grid (Upres 1-4) and Delete / Push Out at obstacles.
- Output: one time-sampled USD file (`vdb/particles_snd.usdc`) with a Points prim per
  type, kept as per-frame files while baking so a bake can resume. The add-on's
  Import Particles button loads them as animated point clouds with a material per type.
  Needs Blender's bundled Python (it has `pxr`).
- Add-on: Secondary Particles panel with Blender's names and defaults; the VRAM
  estimate includes the particle grids and a particle budget (rough).
- Viscosity: Blender's implicit viscosity solve (Strength, on the liquid panel), matching a
  Blender bake of a viscous dam (volume and centre of mass exact at Strength 0.05).
  About 16 ms/frame extra at 64 cells, 0.5 s at 128 cells.
- Diffusion: Blender'"'"'s Diffusion panel (Base, Exponent) as an implicit velocity diffusion before
  the viscosity solve. Matches a Blender bake of a dam (volume exact, centre of mass within
  3 mm over 60 frames). Surface tension is left out: Blender'"'"'s liquid script never applies it.
- Fixed: the volume correction measured the liquid volume including the border layer, which
  drained real fluid when the liquid spread over a wall or floor. This also changes
  0.4.1 liquids that touch walls (they now keep more volume).
- Counts are about half of Blender's with volume correction on, because a correct volume
  has less deep fluid (fewer bubbles). Raise the sampling rates or switch the correction off to match.

## 0.4.1-alpha (2026-10-30)

Liquid surface and volume.

- Surface now follows Blender's mesh step: the `phi` VDB is resampled to
  `mesh_scale` (default 2) and built with the improved particle level set
  (Blender's "Final" generator) or the faster union generator, with Blender's
  radius, smoothing and concavity settings.
- Volume correction (on by default; switch it off in the Liquid panel to match Blender's volume gain): removes the volume gain that FLIP
  accumulates, by adding a small target divergence in the pressure solve.
  Tracks inflows and open-side outflow.
- Add-on: mesh and volume-correction settings, VRAM estimate includes the mesh grid.
- Changing mesh settings marks a bake as stale.

## 0.4.0-alpha (2026-10-30)

Adds liquid (FLIP), following Blender's Mantaflow liquid.

- Solver: FLIP particles with a level-set surface, liquid flows (geometry,
  inflow, outflow), static and moving obstacles, open domain sides.
- Output: level-set `phi` VDB and a particle PLY; the add-on imports a Volume to
  Mesh setup.
- Improvements, on by default and switchable off to match Blender exactly:
  Floor Fix (particles near walls no longer gain speed), Robust Collisions
  (particles and thin walls no longer leak through obstacles).
- Add-on: liquid domain type, liquid panels, VRAM estimate.
- Not yet: volume correction, better surface, in-solver meshing (0.4.1).

## 0.3.0-alpha (2026-10-30)

Adds noise (Blender's wavelet turbulence, "High Resolution").

- Solver: a one-way post-pass builds a finer density (and flame) grid, `upres`
  times finer per axis, from the low-res state. The low-res sim is unchanged.
  The tile and the pass match Blender's noise reference scene.
- Output: the VDB `density`/`flame` grids are high-res, so the existing
  materials work as they are.
- Add-on: Domain > Noise panel (enable, upres, strength, scale, time); the
  VRAM estimate and the limit check include the noise grids.

## 0.2.0-alpha (2026-10-30)

Adds fire and moving obstacles. Noise/upres later.

- Packaging: one ~70 KB zip for all platforms. Warp is downloaded on first use
  with an **Install GPU Engine** button (was a 135 MB zip per platform).
- Solver: moving (animated) obstacles push the smoke, with Blender's obstacle
  velocity (vertex motion per substep, extrapolated and applied at the walls).
  Matches Blender's moving-obstacle reference scene to ~0.1%.
- Add-on: Flow type (Smoke / Fire / Fire + Smoke) with Flame Rate, a per-flow
  emit frame range (a short range makes an explosion), a domain Fire panel,
  animated obstacles, and VRAM estimates that count fire and moving obstacles.

## 0.1.0-alpha

First release. Smoke only.

- GPU smoke solver on NVIDIA Warp, following Blender's Mantaflow gas step order:
  MacCormack advection, buoyancy, vorticity confinement, MGPCG pressure solve.
- Flows and obstacles from mesh objects; border collisions; smoke dissolve.
- OpenVDB sequence output, loaded as a Volume object.
- Blender add-on: Domain, Flow and Obstacle panels, VRAM estimate, Bake,
  Resume, Cancel and Free Bake, progress and ETA.
- Command-line bake (`openbillow_bake.py`) for the render farm, with checkpoints
  and `--resume`.
- Packaged as a Blender extension (Blender 4.5+), zips for linux-x64 and
  windows-x64 (the Windows zip is built but untested on Windows).
