# SPHEREx DR1 level-2 detector images at the Groth Strip cell: data notes

*Notes of 23 November 2026, cited by section 9.4 of `onesky.md`. Later findings on SPHEREx frames, from the fits, are in
`ROADMAP_AND_HANDOFF.md`, sections 5.14 and 5.15; the loader is `stage_s2_union/space_loaders.py`.*

Cell centre: right ascension 214.20 deg, declination +52.80 deg (ICRS). Work done on 2026-11-23.
All file reading was done with `torchfits` 1.3.3 through Pixi (`-e test`); `astropy.wcs` was used only to
evaluate the celestial world coordinate system (WCS) from header dictionaries.

## 0. How to read the tags

Every number is tagged with where it comes from.

| Tag | Meaning |
|---|---|
| **measured, F3** | the one full frame: `data/full_level2_2025W19_2B_0346_1D3_spx_l2b-v27-2026-198.fits` (detector 3, DR1) |
| **measured, C18** | the 18 cut-outs of 0.25 deg (`data/cut_*.fits`): 3 per detector (earliest DR1, latest DR1, one QR3) |
| **measured, H426** | the first 34 560 bytes (primary + IMAGE header) of all 426 exposures covering the cell centre (`data/headers/*.hdr`) |
| **measured, CAL** | calibration files in `data/cal/` (spectral WCS of the six detectors; gain, dark, read noise and zodiacal scaling of detector 3) |
| **measured, TAP** | answers of the Table Access Protocol service, saved in `tap/*.csv` |
| **documentation, ES §n** | SPHEREx Explanatory Supplement, version 2.1 of 2026-11-10, section n: <https://irsa.ipac.caltech.edu/data/SPHEREx/docs/SPHEREx_Expsupp.pdf> |
| **documentation, OV / CUT / SC** | <https://irsa.ipac.caltech.edu/data/SPHEREx/docs/overview_dr1.html>, <https://irsa.ipac.caltech.edu/data/SPHEREx/docs/cutout_tool.html>, <https://irsa.ipac.caltech.edu/data/SPHEREx/docs/spherex_spectral_calibrations.html> |

Paths such as `data/`, `tap/` and `results/` name the files of that day's work. The files, the figures and the analysis
scripts were not kept; section 14 gives the queries and downloads that fetch the data again.

Abbreviations used: HDU = header-data unit of a FITS file; WCS = world coordinate system; SIP = Simple Imaging
Polynomial distortion convention; PSF = point spread function; ePSF = effective PSF (optics convolved with the pixel
response, Anderson and King 2000); DR1 = Data Release 1 (first year, reprocessed); QR3 = Quick Release 3 (second
year, same pipeline); PA = position angle, degrees east of north; MJD = modified Julian date; SWIR / MWIR = short-wave
(detectors 1 to 3) / mid-wave (detectors 4 to 6) infrared.

## 1. What the archive holds for this cell (TAP)

Service: `https://irsa.ipac.caltech.edu/TAP/sync`, table `spherex.obscore` (62 columns, list in `tap/columns.csv`).

**Counts of images whose footprint contains (214.20, +52.80)** (measured, TAP; `tap/counts_by_collection_band.csv`):

| Collection | D1 | D2 | D3 | D4 | D5 | D6 | Total | MJD span |
|---|---|---|---|---|---|---|---|---|
| `spherex_dr1` | 47 | 49 | 36 | 46 | 49 | 36 | 263 | 60805.71 to 61032.43 (2025-05-10 to 2025-12-23) |
| `spherex_qr3` | 21 | 21 | 39 | 21 | 21 | 40 | 163 | 61177.45 to 61229.87 (2026-05-17 to 2026-07-08) |
| `spherex_dr1_deep`, `spherex_qr3_deep` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | the cell is not in a deep field |

- 426 files from 214 distinct pointings (OBSID); each pointing covers the cell with one detector pair, because
  detectors 1/4, 2/5 and 3/6 look at the same sky through a dichroic (measured, H426).
- The visits come in bursts: two seasons in DR1 (MJD 60806 to 60860, and 61015 to 61032) and one in QR3
  (61177 to 61230). Per detector the cell is seen on 9 to 15 distinct days in DR1 and on 6 to 9 in QR3
  (measured, TAP).
- Whole-table sizes (measured, TAP, `tap/collections_all.csv`): `spherex_dr1` 945 725 rows, `spherex_dr1_deep`
  233 681, `spherex_qr3` 379 816, `spherex_qr3_deep` 90 698, plus a small `spherex_dr1_cal` (88 rows).
- One of the 426 footprints is a false positive: for `2025W20_1C_0307_3` detector 3 the cell centre falls at
  y = 2042, two pixels off the detector (measured, H426). So `s_region` is slightly generous.

**Columns that matter** (measured, TAP):

| Column | Content for these rows |
|---|---|
| `obs_id` | pointing identifier, e.g. `2025W19_2B_0346_1` (planning period, large-slew counter, small-slew counter) |
| `obs_collection` | `spherex_dr1`, `spherex_qr3`, ... |
| `energy_bandpassname` | `SPHEREx-D1` ... `SPHEREx-D6` (this is the detector; there is no separate band column) |
| `em_min`, `em_max` [m] | detector limits: D1 0.7455 to 1.1167, D2 1.1033 to 1.6499, D3 1.6301 to 2.4346, D4 2.4027 to 3.8473, D5 3.8113 to 4.4300, D6 4.4115 to 5.0096 µm |
| `em_res_power` | 39.1, 41.4, 40.6, 34.9, 111.6, 127.8 for D1 to D6 |
| `t_min`, `t_max` [MJD], `t_exptime` [s] | `t_exptime` = 113.5826 s for all 426 rows; `t_max - t_min` = 115.1 s |
| `s_ra`, `s_dec`, `s_region`, `s_fov`, `s_pixel_scale` | centre, footprint polygon, 3.485 deg, 6.15 arcsec |
| `access_url` | **not a file**: a DataLink document (`application/x-votable+xml;content=datalink`) |
| `access_estsize`, quality columns | empty. `spherex.plane.quality_flag` and `metrics_*` are empty too |

There is **no quality column to filter on**. Quality lives in the FITS headers (section 3.1). All 426 headers have
`L2DQAFLG = 'Pass'` and `FINAST = 0` (measured, H426), which is what the archive requires for inclusion
(documentation, ES §3.2.12).

**How to get file addresses.** The DataLink document of each row lists the science file, the cut-out service, and
the calibration files used (gain matrix, dark, ePSF, spectral WCS, read noise, non-functional pixels, zodiacal
scaling, helium and aurora templates...), with an S3 key for each (measured; example in `tap/datalink_example.xml`).
A faster route to all file paths in one query is the join of `spherex.plane` and `spherex.artifact`
(`artifact.uri`), used for `tap/covering_artifacts.csv`. Note: a join between `spherex.obscore` and `spherex.plane`
with `CONTAINS(..., o.s_region)` fails with a server error; `CONTAINS(POINT(...), p.poly)` on `spherex.plane` works
(measured, TAP).

File address pattern (measured, TAP and downloads):
`https://irsa.ipac.caltech.edu/ibe/data/spherex/{dr1|qr3}/level2/{planning period}/{l2b-v27-YYYY-DDD}/{detector}/level2_{OBSID}D{detector}_spx_{l2b-v27-YYYY-DDD}.fits`.
The processing tag varies from file to file (17 different tags among the 426, one of them `l2b_retry-v27-2026-274`),
so the address cannot be guessed from the OBSID; take it from the archive. The public S3 bucket is
`nasa-irsa-spherex` (region `us-east-1`) with the same key after `ibe/data/spherex/`; an anonymous HTTPS HEAD
request on one key returned 200 (measured). Full files are 64.9 to 70.2 MB (median 65.6 MB) (measured, TAP).
The cut-out suffix `?center=RA,Dec&size=<deg>` works on the IRSA address (measured; documented at CUT).
Software version in every primary header: `VERSION = '7.0.5'` (measured, C18, F3).

## 2. The sample downloaded

- 18 cut-outs of 0.25 deg centred on (214.20, +52.80): for each detector the earliest DR1 exposure, the latest DR1
  exposure (197 to 227 days later, opposite orientation) and a mid-season QR3 exposure. 4.24 to 4.37 MB each.
- 1 full frame: detector 3, exposure `2025W19_2B_0346_1` (65.6 MB).
- Calibration files: spectral WCS for the six detectors (33.3 MB each), and for detector 3 the absolute gain matrix,
  the dark map, the read-noise parameters and the zodiacal scaling table.
- The first 34 560 bytes of each of the 426 covering files (HTTP range request), 14.7 MB in all.

Total downloaded: **445.5 MB** (limit 600 MB). Manifest: `tap/sample_manifest.csv`. Commands: section 14.

## 3. File structure (measured, F3 and C18)

A level-2 file has **7 HDUs: an empty primary, four images and two binary tables.** The supplement counts six HDUs,
five of them image extensions and one a binary table, and describes the PSF layer as an image cube (documentation,
ES §2.2); **the files win**: the PSF is a binary table named `EPSF`, not `PSF`.

| # | Name | Kind | Shape (full frame) | Type | `BUNIT` | Content |
|---|---|---|---|---|---|---|
| 0 | (primary) | image, no data | - | - | - | only `VERSION` |
| 1 | `IMAGE` | image | 2040 x 2040 | float32 | `MJy / sr` | calibrated surface brightness; zodiacal light **not** subtracted |
| 2 | `FLAGS` | image | 2040 x 2040 | int32 | empty string | bit mask; **tile-compressed (RICE_1)** in the full file, plain image in cut-outs |
| 3 | `VARIANCE` | image | 2040 x 2040 | float32 | `MJy2 / sr2` | per-pixel variance |
| 4 | `ZODI` | image | 2040 x 2040 | float32 | `MJy / sr` | zodiacal light model, `ZODIMDL = 'KEL98_WAVESCL_V1'` |
| 5 | `EPSF` | binary table | 441 or 451 rows x 11 columns | float64 stamps | none | effective PSF, one row per detector zone |
| 6 | `WCS-WAVE` | binary table | 1 row x 3 columns | int32, float32 | none | lookup table for the spectral WCS |

`torchfits.read(path, "FLAGS")` decompresses transparently and returns int32. The whole frame is light-sensitive
(2040 x 2040 active pixels; the 4-pixel reference border is already removed; `JACTIVE = KACTIVE = 2040`).

### 3.1 Header cards a loader needs (all in the `IMAGE` HDU unless stated)

Full dumps with comments: `tap/headers_full_level2_2025W19_2B_0346_1D3_spx_l2b-v27-2026-198.txt` (276 cards in
`IMAGE`) and three cut-out dumps next to it.

**Identity.** `DETECTOR` (integer 1 to 6; "1-3: SWIR, 4-6: MWIR"), `OBSID` (string), `EXPIDN` (integer exposure
identifier), `SPS_TARGET`, `SPS_FLAGS` (`all_sky` for 424 of 426, `all_sky,downlink` for 2), `NON_SURVEY`
(`'False'` for all 426, a string), `OBS_IN_SBAND` (`'True'` for 8 of 426) (measured, H426). There is no keyword
named band or filter; the detector number is the band.

**Celestial WCS, with distortion.** `CTYPE1/2 = 'RA---TAN-SIP' / 'DEC--TAN-SIP'`, `RADESYS = 'ICRS'`,
`CRPIX1/2 = 1020.5`, `CRVAL1/2`, `PC1_1 ... PC2_2` (in degrees per pixel, with `CDELT1/2 = 1.0`), `LONPOLE`,
`LATPOLE`, and a **third-order SIP** set `A_ORDER = B_ORDER = AP_ORDER = BP_ORDER = 3` with all coefficients
`A_p_q`, `B_p_q`, `AP_p_q`, `BP_p_q` for p + q <= 3 (measured; all 426 headers have the same `CTYPE` and order).
Two things are unusual and must be supported:

- the SIP polynomials include **constant and linear terms** (`A_0_0 = -0.38`, `B_0_0 = -1.27`, `A_1_0`, `A_0_1`,
  ... are non-zero) (measured, F3). Many SIP implementations assume terms start at second order.
- the distortion is large: the SIP displacement relative to the linear part has median 9.9 arcsec and maximum
  75 arcsec (12 pixels) over the frame (measured, F3). Ignoring SIP is not an option.

The same celestial WCS cards are repeated in `FLAGS`, `VARIANCE` and `ZODI`.

**Alternate WCS "A"** (`WCSNAMEA = '0-based active pixel coordinates'`, `CTYPE1A = 'LINEAR'`, `CRPIX1A`,
`CRVAL1A = 0`): maps a pixel of the file to the 0-based pixel of the full detector. In the full frame
`CRPIX1A = CRPIX2A = 1.0`; in a cut-out it carries the offset (section 4).

**Alternate WCS "W"**, the spectral WCS: `WCSNAMEW = 'Approximated per-pixel wavelength and bandwidth'`,
`CTYPE1W = CTYPE2W = 'WAVE-TAB'`, `CNAME1W = 'Wavelength'`, `CNAME2W = 'Bandwidth'`, `CUNIT1W = CUNIT2W = 'um'`,
`PS1_0W = PS2_0W = 'WCS-WAVE'` (extension), `PS1_1W = PS2_1W = 'VALUES'` (column), `PS1_2W = 'X'`, `PS2_2W = 'Y'`
(index columns), `PV1_3W = 1`, `PV2_3W = 2` (which slice of `VALUES`), `CRPIX1W = CRPIX2W = 1`,
`CRVAL = CDELT = 1` (measured, F3). See section 5.

**Time.** `TIMESYS = 'UTC'`, `MJDREF = 0.0`, `DATE-OBS = DATE-BEG`, `MJD-OBS = MJD-BEG`, `DATE-AVG`/`MJD-AVG`
(mid-exposure), `DATE-END`/`MJD-END`, `XPOSURE = 113.5826` s ("the scientifically meaningful exposure time"
according to the header comment) and `TELAPSE = 118.1873` s (includes discarded frames). `XPOSURE` is identical
in all 426 headers (measured, H426). Readout: `TSAMP = 1.5349` s per frame, `SURLIM = 77` frames
(77 x 1.5349 = 118.19 s = `TELAPSE`; 74 x 1.5349 = 113.58 s = `XPOSURE`) (measured, F3). The on-board processing
fits a slope to the non-destructive reads ("sample up the ramp", SUR in the flag names).

**Pointing plan and spacecraft.** `SPS_ELON`, `SPS_ELAT`, `SPS_EPA` (planned boresight in ecliptic coordinates and
position angle of the focal-plane y axis east of ecliptic north; only 0.0 or 180.0), `X_SC`, `Y_SC`, `Z_SC`,
`VX_SC`, ... (geocentric position and velocity at start, middle and end), `SGT_MIN_GCD2SAA` (distance to the South
Atlantic Anomaly). The supplement names the first three `SPS_LON_ECL`, `SPS_LAT_ECL`, `SPS_PA_ECL`
(documentation, ES §2.2); **the files use `SPS_ELON`, `SPS_ELAT`, `SPS_EPA`**. The supplement also says detector
and mirror temperatures are in the header; there is no temperature card in these files (measured, F3, C18).

**Orientation flag.** `DETCOORD = 'sky'` with the comment "MWIR pixels flipped on X to match SWIR view": all six
detectors are delivered with the same sky parity (confirmed in section 8).

**Quality and contamination.** `L1DQAFLG`, `L2DQAFLG` (`'Pass'`), `FINAST` (0 = good fine astrometry),
`MATCH_NSTARS`, `ASTRONETSOLVED`; per-flag pixel counts as long keywords with a space in the name
(`L2 N_TRANSIENT`, `L2 N_SOURCE`, `L2 N_OUTLIER`, `L2 N_PERSIST`, ...; the HIERARCH convention), `PXSRCMSK`
(percentage of pixels with the SOURCE flag), `AURORA_CORR`, `AURORA_CONT` ("True if AURORA_CORR > 0.2"),
`SHUTTLE_GLOW_CORR`, `SHUTTLE_GLOW_CONT` ("True if SHUTTLE_GLOW_CORR > 0.2"), `HE_AIRGLOW_CONT` ("True for
detectors 1 and 2, False otherwise", so it carries no per-exposure information).
Detectors 1 and 2 only: a helium airglow fit, `HE_AG_MODL = '[k0 + k1*(X-X0)] * template'`, `HE_AG_AMPL`,
`HE_AG_XSLOPE`, `HE_AG_CHI2R`, `HE_AG_BKG_*` (second-order polynomial background) (measured, C18). The fitted
airglow is **not** subtracted (documentation, ES §4.3.3).
Among the 426 exposures: `AURORA_CONT` true for 11 (all detector 1), `SHUTTLE_GLOW_CONT` true for 26 (all
detector 5, 26 of 70) (measured, H426).

**Calibration and pipeline.** `VERSION = '7.0.5'` (primary), `DATE` (HDU creation), and `HISTORY` cards listing
each pipeline module with its version (for example "Create Variance Map, SSDC-MS-011 v4.2", "Get Zodi Model,
SSDC-MS-022 v2.4") and each calibration product with an identifier (`[CALIB] abs_gain_matrix <uuid>`, `dark`,
`epsf`, `sip`, `spectral_wcs`, `readnoise_pars`, `nonlinear_pars`, `nonfunc_v2`, `dichroic`, `gain_factors`,
`xtalk_class1/2`, `zodi_scaling_v2`; detectors 1 and 2 add `he_template`, `aurora_template`). The identifiers are
opaque; the file names come from the DataLink document. The DR1 and QR3 files of the sample point to the **same**
calibration set (`cal-agm-v8-2026-191`, `cal-swcs-v5-2026-191`, `cal-epsf-v1/v2-2026-191`, ...) (measured, TAP
DataLink of one DR1 and one QR3 exposure of detector 3).

**Gain and read noise: not in the header.** There is no `GAIN` or `RDNOISE` card. The conversion is the absolute
gain matrix (a 2040 x 2040 image in `MJy s / (electron sr)`) and the read noise is a per-pixel map; both are
separate calibration files (section 6.3). `PSTHRESH = 0.1` [electron/s] is the persistence flag threshold.

**PSF and solid angle.** `PSF_FWHM` [arcsec] (a per-detector constant, see section 7), `OMEGA_MEDIAN` and
`OMEGA_STDDEV` [arcsec^2] (median and scatter of the pixel solid angle over the frame; 37.86 and 0.20 for F3).

**`FLAGS` header.** Bit definitions as triplets `MSKNnnnn` (name), `MSKMnnnn` (integer value of the bit),
`MSKDnnnn` (description), 22 bits defined; `EXTTYPE = 'MASK'`. Kept in cut-outs (measured, C18).

**`ZODI` header.** `ZODIMDL = 'KEL98_WAVESCL_V1'` and a pointer to the supplement.

**`EPSF` header.** `DETECTOR`, `OVSMPX = OVSMPY = 5`, `ORDERING = 'x-fast then y'`, `KEEPNAT = 3.5`,
`KEEPOS = 17.5`, `SMOOTH = 'quartic'`, `MAXIT = 10`, `DETCOORD = 'sky'`, `GEOMSRC = 'uniform active-pixel tiling'`,
`CWAVESRC = 'spectral_wcs CWAVE'`. Columns: `BINX`, `BINY` (int32), `XCENTER`, `YCENTER`, `XWIDTH`, `YWIDTH`
(float32, pixel), `NSTAR` (int32), `NEFF_MEAN` (float32), `CWAVE`, `CBAND` (float32, um), `EPSF` (`1089D`,
`TDIM = (33,33)`).

**`WCS-WAVE` header.** One row; columns `X` (`9J`), `Y` (`14J`), `VALUES` (`252E`, `TDIM = (2,9,14)`) for
detector 3; `DETECTOR`, `DETCOORD = 'sky'`. The table has a different size on other detectors (row width 720 bytes
for detectors 1 and 6 against 1100 for detector 3), so read `TDIM`, do not hard-code it.

## 4. What a cut-out keeps (measured, C18 against F3)

- **All 7 HDUs are kept.** A 0.25 deg request gives 146 x 146 pixels (0.2494 deg).
- `IMAGE`, `FLAGS`, `VARIANCE`, `ZODI` are cropped. `FLAGS` becomes an **uncompressed** int32 image and keeps the
  bit definitions.
- `EPSF` and `WCS-WAVE` are copied **whole** (all 441 or 451 zones, the full lookup table). This is why a cut-out
  is still 4.3 MB: about 3.9 MB of it is the PSF table.
- The celestial WCS is kept with a shifted reference pixel (`CRPIX1/2` reduced by the offset); the SIP
  coefficients are unchanged, which is correct because SIP is defined relative to `CRPIX`.
- The offset to full-detector coordinates is carried twice: in the "A" system (`CRPIX1A = -917`, `CRPIX2A = -116`
  in the detector 3 example, meaning 0-based detector x = 1-based cut-out x + 917) and in the "W" system
  (`CRPIX1W = -917`, `CRPIX2W = -116`). With $p$ the 1-based pixel of the file,

  $$ x_\mathrm{det,1} = (p_1 - \mathrm{CRPIX1W})\,\mathrm{CDELT1W} + \mathrm{CRVAL1W}, \qquad x_\mathrm{det,0} = x_\mathrm{det,1} - 1 . $$

  The detector coordinates are needed for three things: the wavelength, the PSF zone, and any per-pixel
  calibration map.
- Everything else in the header (time, flags counts for the **whole** frame, HISTORY) is copied unchanged.

## 5. Wavelength (measured, F3, C18, CAL; documentation, ES §4.3.1)

**Yes, the spectral WCS is a lookup table.** `WCS-WAVE` holds index vectors `X` and `Y` (1-based full-detector
pixel positions of the nodes) and `VALUES[k, i, j]` with k = 1 the central wavelength and k = 2 the bandwidth, both
in micrometres, to be interpolated bilinearly (FITS "-TAB" convention). For detector 3 the nodes are
X = 1, 256, 511, 766, 1021, 1275, 1530, 1785, 2040 and Y = 1, 36, 71, 105, 140, 141, 379, 617, 855, 1091, 1326,
1564, 1802, 2040 (denser near the dichroic edge). In row-major memory order the array is `VALUES.reshape(14, 9, 2)`,
indexed [y node, x node, quantity].
(`wave_tab_eval`); it needs the detector offset of section 4.

**But the lookup table is for display.** The documentation asks that science use the per-pixel maps `CWAVE`
(central wavelength, defined as the median of the pixel's transmission curve) and `CBAND` (bandwidth, defined as
`CWAVE` divided by the measured resolving power) in the separate calibration file
`spectral_wcs_D{n}_spx_cal-swcs-v5-2026-191.fits` (2040 x 2040 float32 each, in micrometres, 33.3 MB per detector)
(documentation, ES §4.3.1). Measured difference, lookup table minus `CWAVE`:

- cut-outs: median −0.2 to +1.5 nm, maximum 0.4 to 5.5 nm (table in section 5.1), that is at most about 5 % of the
  bandwidth;
- full frame of detector 3: median +0.59 nm, 99 % of pixels within 1.2 nm (1.2 % of the bandwidth at the median,
  2.5 % at the 99th percentile); 0.045 % of pixels differ by more than 2 nm, almost all with the DICHROIC flag; a
  few tens of isolated pixels of the `CWAVE` map itself are wild (difference up to 655 nm, the `WLERRMAX` card of
  the calibration file). The positive bias between nodes is the usual error of bilinear interpolation of a curved
  surface.

**Central wavelength and bandwidth at a pixel**: $\lambda(x, y) = \mathrm{CWAVE}[y_\mathrm{det,0}, x_\mathrm{det,0}]$,
$\Delta\lambda(x, y) = \mathrm{CBAND}[y_\mathrm{det,0}, x_\mathrm{det,0}]$, resolving power
$R = \lambda / \Delta\lambda$. The maps are in the same "sky" orientation as the images (`DETCOORD = 'sky'`), so
no flip is needed (measured, CAL). The bandpass shape is not in the image files; averaged transmission curves per
spectral channel are a separate tar file (documentation, SC), and those are in detector orientation (flipped in x
for detectors 4 to 6).

**Geometry of the wavelength map** (measured, F3 + CAL, detector 3): wavelength runs along **y**, decreasing with
increasing y, from 2.419 µm at y = 0 to 1.616 µm at y = 2039 on the centre column. Lines of constant wavelength
are curved (a "smile"): at y = 1020 the wavelength is 1.982 µm in the centre and 2.005 µm at both edges, a
difference of 23 nm, equivalent to about 69 rows. The other five detectors also have dλ/dy < 0 in all 18 cut-outs.
Detector ranges from the `CWAVE` maps: D1 0.735 to 1.127, D2 1.085 to 1.668, D3 1.616 to 2.440, D4 2.395 to 3.867,
D5 3.798 to 4.446, D6 4.401 to 5.025 µm (measured, CAL); neighbouring detectors overlap slightly.

### 5.1 Wavelength at the cut-out centre and its gradient (measured, C18 + CAL)

| Detector | Set | λ centre [µm] | Bandwidth [µm] | R | λ range in cut-out [µm] | dλ/dy [nm/pixel] | dλ/dx [nm/pixel] | Lookup − map: median, max abs [nm] |
|---|---|---|---|---|---|---|---|---|
| 1 | dr1 | 0.9040 | 0.0223 | 40 | 0.890 to 0.918 | -0.185 | 0.007 | 0.27, 0.8 |
| 1 | dr1 | 0.9358 | 0.0241 | 39 | 0.921 to 0.951 | -0.190 | 0.013 | 0.38, 0.8 |
| 1 | qr3 | 1.0854 | 0.0297 | 37 | 1.068 to 1.103 | -0.223 | -0.011 | 0.17, 0.6 |
| 2 | dr1 | 1.4646 | 0.0358 | 41 | 1.441 to 1.488 | -0.302 | 0.020 | 0.26, 0.7 |
| 2 | dr1 | 1.2463 | 0.0297 | 42 | 1.226 to 1.267 | -0.253 | 0.028 | 0.16, 0.6 |
| 2 | qr3 | 1.2081 | 0.0294 | 41 | 1.190 to 1.227 | -0.248 | -0.008 | 0.30, 2.2 |
| 3 | dr1 | 2.3382 | 0.0588 | 40 | 2.305 to 2.372 | -0.459 | -0.001 | 0.55, 1.5 |
| 3 | dr1 | 1.6437 | 0.0395 | 42 | 1.619 to 1.669 | -0.327 | 0.014 | 0.72, 1.1 |
| 3 | qr3 | 1.9730 | 0.0480 | 41 | 1.943 to 2.005 | -0.387 | -0.036 | 0.40, 1.2 |
| 4 | dr1 | 3.0159 | 0.0851 | 35 | 2.963 to 3.071 | -0.709 | 0.024 | 0.38, 2.7 |
| 4 | dr1 | 3.1392 | 0.0924 | 34 | 3.081 to 3.197 | -0.734 | 0.046 | -0.07, 2.9 |
| 4 | qr3 | 3.7151 | 0.1052 | 35 | 3.650 to 3.783 | -0.859 | -0.047 | 1.50, 5.5 |
| 5 | dr1 | 4.2435 | 0.0371 | 114 | 4.219 to 4.267 | -0.304 | 0.018 | 0.08, 0.4 |
| 5 | dr1 | 3.9999 | 0.0363 | 110 | 3.976 to 4.024 | -0.289 | 0.030 | 0.18, 0.6 |
| 5 | qr3 | 3.9541 | 0.0364 | 109 | 3.932 to 3.977 | -0.285 | -0.011 | 0.20, 0.4 |
| 6 | dr1 | 4.9505 | 0.0380 | 130 | 4.927 to 4.974 | -0.311 | -0.001 | -0.23, 2.0 |
| 6 | dr1 | 4.4284 | 0.0341 | 130 | 4.407 to 4.449 | -0.265 | 0.010 | 0.44, 1.2 |
| 6 | qr3 | 4.6908 | 0.0365 | 129 | 4.668 to 4.715 | -0.293 | -0.027 | 0.13, 1.0 |

Reading: **across a 0.25 deg cut-out the wavelength changes by 1.1 to 1.3 bandwidths**, almost entirely along y
(0.18 to 0.86 nm per pixel; the x gradient is 9 to 500 times smaller here). A cut-out is therefore not a
monochromatic image: each row has its own wavelength, and one bandwidth corresponds to about 120 to 130 rows.
Measured resolving power: 37 to 42 for detectors 1 to 3, 34 to 35 for detector 4, 109 to 114 for detector 5, 129 to
130 for detector 6 (the belief "35 to 130" holds).

## 6. IMAGE, ZODI and VARIANCE

### 6.1 Levels (measured, C18 and F3; blank sky = pixels with FLAGS == 0)

| Detector | Set | λ [µm] | IMAGE sky [MJy/sr] | ZODI [MJy/sr] | ZODI/IMAGE | IMAGE − ZODI | Median √VARIANCE | Unflagged fraction | Scatter ratio A | Scatter ratio B (x, y) | Slope b [MJy/sr] | Photon share at sky |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | dr1 | 0.904 | 0.1401 | 0.1145 | 0.82 | 0.0256 | 0.0146 | 0.64 | 1.032 | 0.973, 0.978 | 0.00121 | 0.80 |
| 1 | dr1 | 0.936 | 0.1599 | 0.1298 | 0.81 | 0.0301 | 0.0153 | 0.66 | 1.035 | 0.986, 0.969 | 0.00121 | 0.83 |
| 1 | qr3 | 1.085 | 0.5195 | 0.1217 | 0.23 | 0.3978 | 0.0255 | 0.64 | 1.452 | 0.990, 1.001 | 0.00119 | 0.96 |
| 2 | dr1 | 1.465 | 0.1582 | 0.1231 | 0.78 | 0.0350 | 0.0143 | 0.58 | 1.035 | 1.000, 0.997 | 0.00114 | 0.88 |
| 2 | dr1 | 1.246 | 0.1739 | 0.1410 | 0.81 | 0.0329 | 0.0155 | 0.63 | 1.101 | 1.009, 0.993 | 0.00122 | 0.88 |
| 2 | qr3 | 1.208 | 0.1460 | 0.1205 | 0.83 | 0.0255 | 0.0147 | 0.58 | 1.041 | 1.004, 0.999 | 0.00126 | 0.84 |
| 3 | dr1 | 2.338 | 0.0951 | 0.0762 | 0.80 | 0.0190 | 0.0119 | 0.62 | 1.079 | 1.019, 1.037 | 0.00110 | 0.75 |
| 3 | dr1 | 1.644 | 0.1573 | 0.1324 | 0.84 | 0.0248 | 0.0149 | 0.61 | 1.020 | 0.981, 0.978 | 0.00122 | 0.86 |
| 3 | qr3 | 1.973 | 0.1151 | 0.0952 | 0.83 | 0.0199 | 0.0124 | 0.61 | 1.051 | 1.019, 0.995 | 0.00112 | 0.85 |
| 4 | dr1 | 3.016 | 0.0751 | 0.0566 | 0.75 | 0.0185 | 0.0095 | 0.61 | 1.089 | 1.002, 1.017 | 0.00095 | 0.80 |
| 4 | dr1 | 3.139 | 0.0849 | 0.0710 | 0.84 | 0.0139 | 0.0099 | 0.61 | 1.095 | 1.019, 1.025 | 0.00092 | 0.79 |
| 4 | qr3 | 3.715 | 0.0899 | 0.0746 | 0.83 | 0.0153 | 0.0100 | 0.61 | 1.069 | 1.013, 1.007 | 0.00091 | 0.82 |
| 5 | dr1 | 4.244 | 0.1680 | 0.1381 | 0.82 | 0.0299 | 0.0303 | 0.67 | 1.011 | 0.989, 0.997 | 0.00366 | 0.67 |
| 5 | dr1 | 4.000 | 0.1622 | 0.1417 | 0.87 | 0.0205 | 0.0289 | 0.66 | 1.009 | 0.982, 0.994 | 0.00355 | 0.69 |
| 5 | qr3 | 3.954 | 0.1105 | 0.0944 | 0.85 | 0.0162 | 0.0254 | 0.66 | 1.014 | 0.994, 0.985 | 0.00353 | 0.61 |
| 6 | dr1 | 4.950 | 0.4233 | 0.3905 | 0.92 | 0.0328 | 0.0550 | 0.74 | 1.014 | 0.996, 0.983 | 0.00559 | 0.78 |
| 6 | dr1 | 4.428 | 0.2872 | 0.2634 | 0.92 | 0.0238 | 0.0423 | 0.73 | 1.000 | 0.974, 0.988 | 0.00472 | 0.76 |
| 6 | qr3 | 4.691 | 0.3288 | 0.3012 | 0.92 | 0.0277 | 0.0463 | 0.71 | 1.029 | 0.980, 0.999 | 0.00513 | 0.79 |
| 3 | dr1 (full) | 2.338 | 0.1137 | 0.0935 | 0.82 | 0.0202 | 0.0126 | 0.65 | 1.047 | 0.997, 1.001 | 0.00115 | 0.81 |

Columns: "IMAGE sky" and "ZODI" are medians over blank pixels. "Scatter ratio A" = robust scatter (1.4826 x median
absolute deviation) of IMAGE minus a second-order polynomial background, divided by the median of √VARIANCE.
"Scatter ratio B" = the same for differences of horizontally (x) or vertically (y) adjacent blank pixels of
$z$ = residual / √VARIANCE, divided by √2; it is insensitive to any smooth background. "Slope b" and "photon share"
are defined in 6.3. For the full frame the ratios are medians over 100 tiles of 146 x 146 pixels and the λ column is
the value at the cell centre.

- **Units**: `MJy / sr` (surface brightness), float32. One pixel of 37.86 arcsec² at 1 MJy/sr is 890 µJy
  ($F_\nu[\mu\mathrm{Jy}] = 23.504\; I[\mathrm{MJy/sr}]\;\Omega[\mathrm{arcsec}^2]$).
- **Typical sky level** at this field (ecliptic latitude +59): 0.075 to 0.17 MJy/sr for detectors 1 to 5 (helium
  exposure aside), 0.29 to 0.42 MJy/sr for detector 6 (thermal zodiacal emission rising). One-exposure noise per
  pixel: 0.009 to 0.016 MJy/sr for detectors 1 to 4, 0.025 to 0.030 for detector 5, 0.042 to 0.055 for detector 6,
  that is a signal-to-noise ratio of the sky itself of only 4 to 11 per pixel.
- **IMAGE includes the zodiacal light; ZODI is a model that has not been subtracted.** Measured: ZODI is 75 to 92 %
  of the blank-sky IMAGE level in 17 of 18 cut-outs. The documentation agrees: "Importantly, this ZL median signal
  is not subtracted from the LVF images." (ES §3.2.11). ZODI is the Kelsall et al. (1998) model, modified, times a
  wavelength-dependent scale factor fitted to first-year SPHEREx data at Galactic latitude above 30 deg
  (documentation, ES §3.2.11); the scale table is a calibration file (76 wavelengths for detector 3, scale 0.967 to
  1.227, quoted errors 0.0016 to 0.09; measured, CAL).
- **ZODI is a good shape template but leaves a positive pedestal.** In the full frame the ratio ZODI/IMAGE on
  blank sky stays between 0.823 and 0.837 across the whole wavelength range (10 horizontal bands), while
  IMAGE − ZODI rises smoothly from 0.015 MJy/sr at 2.39 µm to 0.023 MJy/sr at 1.66 µm (measured, F3). Over the
  cut-outs IMAGE − ZODI is +0.014 to +0.035 MJy/sr. The residual is what the model does not contain (diffuse
  Galactic light, unresolved galaxies and faint stars below the mask limit, airglow, model error). A fit must keep
  a free smooth background per exposure; subtracting ZODI alone is not enough.
- ZODI is a pure model: finite on every pixel, including pixels where IMAGE is NaN, and smooth (it follows the
  wavelength map; row-to-row structure 0.6 % from the "smile") (measured, F3).
- **The helium line.** The detector 1 QR3 cut-out sits at 1.085 µm, on the atmospheric helium line at 1.083 µm:
  its sky is 0.52 MJy/sr against a ZODI of 0.12 (ZODI/IMAGE = 0.23), and ratio A jumps to 1.45 because the line
  makes a steep structure across the rows that a low-order polynomial cannot follow, while ratio B stays at 1.00:
  the variance is right, the background model is wrong (measured, C18). The documentation says the line is a few
  to 30 times brighter than the zodiacal light and affects detectors 1 and 2 (ES §2.3). Header: `HE_AG_AMPL` and a
  template file exist to model it; `AURORA_CORR = 0.267` for that same exposure.
- **Extreme values exist**: the full frame ranges from −254 to +47 828 MJy/sr (measured, F3), all on flagged
  pixels except the rare cases of section 6.5.
- **NaN**: 222 pixels of the full frame are NaN in IMAGE, and exactly the same 222 in VARIANCE. Every one is
  flagged: all carry OVERFLOW + SUR_ERROR ("early overflow", no usable slope), most also NONFUNC or BLOOM. No
  unflagged NaN in any of the 19 files (measured). VARIANCE is strictly positive wherever finite.

### 6.2 Is VARIANCE a variance in (MJy/sr)², and is it right?

Yes. `BUNIT = 'MJy2 / sr2'`, `UTYPE = 'VarianceUncertainty'`. On blank sky, the robust scatter of IMAGE after
removing a smooth background, divided by √VARIANCE (measured, C18 and F3, table above):

- ratio A (polynomial background): **1.00 to 1.10** in 17 of 18 cut-outs (median 1.035); 1.45 on the helium line;
- ratio B (adjacent-pixel differences): **0.97 to 1.04** in all 18, including the helium one.

So the shipped variance describes the pixel-to-pixel noise to within about 3 %; the extra 0 to 10 % in ratio A is
sky structure and background mismatch, not noise. The correlation coefficient of $z$ between adjacent blank pixels
is +0.01 to +0.12 (lag 1 in x or y), and still +0.01 to +0.10 at lag 2 and on the diagonal, the helium exposure
aside (measured, C18, F3; `results/full_frame.log`). A slowly decaying positive correlation points to unresolved sky and background
residuals rather than to charge sharing between neighbours, but the two were not separated.

### 6.3 What the variance contains, and how it scales with IMAGE

**The variance includes the photon (Poisson) noise of everything that lands on the pixel: sky, sources and dark
current, plus read noise.** It is not a sky-plus-read-noise map.

- On bright pixels without a bad flag (more than 20 σ above the sky) the variance is 3 to 13 times the blank-sky
  variance while IMAGE is 3 to 14 times the sky (measured, C18): it rises on sources.
- Variance against IMAGE is a straight line, $\mathrm{Var} = a + b\,I$, with $b$ in the table above: about
  0.0009 to 0.0013 MJy/sr for detectors 1 to 4, 0.0035 to 0.0037 for detector 5, 0.0047 to 0.0056 for detector 6.
- The documentation gives the estimator (ES §3.2.3, from Robberto 2007), for a slope fitted to $N$ uniformly
  spaced reads over an integration time $T$, in electron units:

  $$ \mathrm{Var}(F) = \frac{1}{T^2}\left[\sigma_\mathrm{det}^2(i,j,N) + \frac{6}{5}\,\frac{N^2+1}{N^2-1}\,F\,T\right], $$

  where $F$ is the **measured** slope in electrons per second (dark current included, since the dark is subtracted
  later) and $\sigma_\mathrm{det}$ the per-pixel electronic noise measured before launch. In image units, with $G$
  the absolute gain matrix in (MJy/sr)/(electron/s) and $D$ the dark map,

  $$ \mathrm{VARIANCE} \simeq G^2\left[\sigma_\mathrm{read}^2 + \frac{6}{5\,T}\left(\frac{\mathrm{IMAGE}}{G} + D\right)\right], \qquad b = \frac{6\,G}{5\,T}. $$

- **Checked on the full frame with the detector 3 calibration files** (measured, F3 + CAL): a straight-line fit of
  VARIANCE/G² against IMAGE/G + D gives slope x T = **1.185** with T = `XPOSURE` = 113.58 s (expected 1.2), and an
  intercept of 0.00243 (electron/s)². After removing the photon term, the remainder has median
  0.00228 (electron/s)², which is 0.89 times the `READNOISE-2` map (median 0.00257) with a pixel-by-pixel
  correlation of 0.96. So $\sigma_\mathrm{read}^2 \approx$ `READNOISE-2`, i.e. about 0.05 electron/s, or 5.4 to
  5.8 electrons over the exposure.
- **Disagreement with the documentation on the read-noise file**: the supplement gives the unit of the map as
  electrons and names the extensions `READOUT-1` and `READOUT-2` (ES §4.3.4). In the file they are named
  `READNOISE-1` and `READNOISE-2`, have no `BUNIT`, are 2048 x 2048 (reference pixels included; crop `[4:2044,
  4:2044]`), and `READNOISE-2` behaves as a **variance of the slope in (electron/s)²** (median 0.0026), not as
  electrons. `READNOISE-1` (median 142, "single read") did not match any simple form I tried. The files win; the
  unit should be confirmed with the helpdesk before use.
- Gain for detector 3: median 0.1085 (MJy/sr)/(electron/s), 1st to 99th percentile 0.101 to 0.334 (it rises steeply
  in the dichroic corner). 1 MJy/sr is 9.2 electron/s, about 1050 electrons per exposure; the blank sky is about
  1.05 electron/s, about 120 electrons per exposure; median dark −0.004 electron/s (measured, CAL).
- **The images are photon-noise limited**: photon share of the blank-sky variance, $bI/(a+bI)$, is 0.61 to 0.96
  (table above; 0.82 from the electron-unit model on the full frame).
- Special cases (documentation, ES §3.2.3): for OVERFLOW pixels the number of reads is inferred and only photon
  noise is counted; for TRANSIENT pixels the electronic noise for the minimum number of reads is used. Both kinds
  are flagged and should be dropped anyway.

### 6.4 A trap: the variance is computed from the noisy pixel value itself

Because $F$ in the formula is the measured slope of that same pixel, **VARIANCE is correlated with the noise
realisation of IMAGE**: a pixel that fluctuated upward gets a larger variance. Measured consequences on blank sky
(C18, `results/var_coupling.log`):

- correlation between the residual and VARIANCE: +0.08 to +0.69;
- the distribution of $z$ = residual/√VARIANCE is **skewed**: the lower half-width (median minus 16th percentile)
  is 1.04 to 1.11 and the upper one 0.94 to 1.06; skewness −0.21 to −0.49 (helium exposure aside). With a variance
  recomputed from the smooth background, $a + b\,B(x,y)$, the two half-widths agree within 4 % (6 to 8 % in two
  detector 4 cut-outs) and the skewness drops to between −0.13 and +0.03;
- **an inverse-variance weighted mean is biased low by 0.08 to 0.14 σ per pixel** (weighted minus unweighted mean
  of the residual, in units of the median standard deviation). The size agrees with the expectation
  $-b$ per pixel, i.e. $b/\sigma$ = 0.08 to 0.14.

A bias of a tenth of a sigma **per pixel, with the same sign everywhere** does not average down: over the 13 000
unflagged pixels of a cut-out it is about 11 standard errors of the mean. A likelihood that uses VARIANCE as fixed
per-pixel weights will pull the sky (and faint fluxes) low by about $b$ (0.001 MJy/sr for detectors 1 to 4, 0.004
to 0.006 for detectors 5 and 6, that is 1 to 3 % of the sky). The cure is standard: take the variance from the
**model**, not from the data, using the relation of 6.3 (or, as a cheaper approximation, from a smoothed image).
(With the smooth variance the weighted-mean bias is zero almost by construction, so that number is not an
independent test; the disappearance of the skew is.)

### 6.5 Tails

Among unflagged pixels, 0.03 % of the full frame (819 of 2.70 million) and 0 to 0.1 % of each cut-out lie more
than 5 σ from the local sky (σ = median √VARIANCE of the file), against 6 x 10⁻⁵ % for a Gaussian; in detectors 4
to 6 most of them are **negative** (measured, `results/flags.log`). The positive ones include faint sources below
the mask limit. One unflagged pixel in a detector 4 cut-out has IMAGE = 42 MJy/sr (sky 0.085)
with VARIANCE = 2323. The flags are good but not complete; the noise model needs a robust tail or a clipping step.

## 7. FLAGS (measured, F3 and C18; meanings from the FLAGS header and from documentation, ES §3.2.5 Table 16)

int32 bit mask. Fraction of pixels with each bit:

| Bit | Value | Name | Meaning (header; details from ES) | Full frame D3 | Cut-outs: min / median / max | Use |
|---|---|---|---|---|---|---|
| 0 | 1 | TRANSIENT | transient (cosmic ray) detected on board during the ramp fit; also set by charge spilling from a saturated neighbour | 0.58 % | 0.39 / 0.83 / 2.12 % | drop |
| 1 | 2 | OVERFLOW | overflow threshold (about half of full well) reached during the ramp | 0.010 % | 0.005 / 0.026 / 0.12 % | drop (saturated) |
| 2 | 4 | SUR_ERROR | on-board processing error; with bit 0 or 1 it means an early transient or early overflow | 0.39 % | 0.24 / 0.55 / 1.25 % | drop |
| 6 | 64 | NONFUNC | permanently unusable (static map) | 0.29 % | 0.16 / 0.35 / 0.87 % | drop |
| 7 | 128 | DICHROIC | throughput below 50 % because of the dichroic; detectors 3 and 4 only | 2.64 % | 0 in all 18 | drop |
| 9 | 512 | MISSING_DATA | on-board data lost | 0 | 0 | drop |
| 10 | 1024 | HOT | hot pixel in this exposure | 2 pixels | 0 | drop |
| 11 | 2048 | COLD | anomalously low signal in this exposure | 0.049 % | 0.010 / 0.049 / 0.080 % | drop |
| 12 | 4096 | FULLSAMPLE | pixel whose full sample history was downlinked (rotating 8 x 32 region); ES says informational, not for science | 240 pixels | 0 | drop |
| 14 | 16384 | PHANMISS | phantom-pixel correction not applied | 0 | 0 | drop |
| 15 | 32768 | NONLINEAR | non-linearity correction unreliable | 0 | 0 | drop |
| 17 | 131072 | PERSIST | persistent charge above 0.1 electron/s (`PSTHRESH`) | 0.22 % | 0 / 0.094 / 0.48 % | drop |
| 19 | 524288 | OUTLIER | flagged by sigma-clipping of the median-filtered, source-masked image | 2.58 % | 1.41 / 2.00 / 3.11 % | drop, with a caveat (below) |
| 20 | 1048576 | CROSSTALK | electrical crosstalk image of a bright source | 0 | 0 / 0 / 0.07 % (2 files) | drop |
| 21 | 2097152 | SOURCE | within the mask radius of a catalogued source | 29.3 % | 22.8 / 32.8 / 38.7 % | **source marker, keep** |
| 22 | 4194304 | GHOST | optical ghost of a bright source inside the frame | 0 | 0 | drop |
| 23 | 8388608 | GHOST_FPA | ghost from a source on another detector; unused, to be removed (ES) | 0 | 0 | ignore |
| 24 | 16777216 | GHOST_EXT | ghost from a source outside the field; still being developed (ES) | 0 | 0 | drop |
| 25 | 33554432 | STREAK | satellite streak found by the outlier module | 0 | 0 / 0 / 2.16 % (1 file) | drop |
| 26 | 67108864 | BLOOM | charge blooming from a bright source | 0.027 % | 0 / 0.023 / 0.047 % | drop |
| 27 | 134217728 | SNOWBALL | snowball (very large cosmic-ray event) | 0.012 % | 0 / 0 / 0.75 % | drop |
| 28 | 268435456 | HALO | halo around a transient; ES advises care | 1.59 % | 0.99 / 2.11 / 6.84 % | drop (see below) |

- No bit outside this list is set in any of the 19 files. The definitions are identical in DR1 and QR3 headers.
- The supplement lists a bit 29, `SATELLITE_HALO`; **the headers do not define it** and it never occurs in the
  sample, although a header counter `L2 N_SAT_HALO` exists (0 here). Treat bit 29 as "drop" if it appears.
- **Only bit 21 (SOURCE) marks sources.** It covers a disc around every catalogued unresolved source brighter than
  19 AB magnitude, with a radius that grows with brightness; resolved galaxies are not masked; the mask can be too
  small or too large when the catalogue magnitude is wrong (documentation, ES §3.2.9, §2.4). About 30 % of pixels
  carry it at this latitude. SOURCE pixels are good data.
- Pixels to drop for a fit: every bit except SOURCE, i.e. `(FLAGS & ~2097152) != 0`, plus any non-finite IMAGE or
  VARIANCE (always already flagged in the sample). This removes 3.1 to 8.4 % of the pixels of a cut-out (median
  4.7 %; 7.2 % of the full frame); 58 to 74 % of pixels have no flag at all, and 92 to 97 % are usable when SOURCE
  pixels are kept (measured, C18, F3).
- **Caveat on OUTLIER for a model that fits sources.** The outlier module runs on the source-masked image and flags
  pixels above a threshold in units of the variance (documentation, ES §3.2.10). A real faint source, a transient
  or a moving object that is not in the reference catalogue can therefore be flagged OUTLIER. Dropping OUTLIER is
  safe for the sky background and for catalogued sources, but it can remove genuine uncatalogued signal. Not
  quantified here.
- HALO is advisory in the documentation; it is 1 to 7 % of pixels. Dropping it is the conservative
  choice; whether keeping it biases a fit was not tested.
- The cosmic-ray rate is high: 0.4 to 2 % of pixels per 114 s exposure carry TRANSIENT. Transients in the first
  10 s may be unflagged, and neighbours of flagged cosmic rays can hold excess signal (documentation, ES §3.2.5,
  §2.3); this matches the excess of unflagged outliers measured in 6.5.

## 8. Effective PSF (measured, C18; conventions from documentation, ES §4.1.2 and §4.2.3)

- **Shape and sampling.** One 33 x 33 float64 stamp per zone, oversampled by 5 in each direction, so a stamp spans
  6.6 native pixels (±20 arcsec). The peak is at sample (16, 16) (within ±1 sample in a few zones of detectors 2
  to 4).
- **Zones.** Detectors 1, 2, 4, 5, 6: 21 x 21 = 441 zones of 97.14 x 97.14 pixels. Detector 3: 11 (x) x 41 (y) = 451
  zones of 185.45 x 49.76 pixels (finer along the wavelength direction). Row index = `BINY * nx + BINX` (checked).
  `XCENTER`, `YCENTER`, `XWIDTH`, `YWIDTH` are in 0-based detector pixels with the first zone starting at −0.5.
  The layout differs from the earlier quick releases, which shipped an image cube (documentation, ES §2.2); code or
  tutorials written for those do not apply.
- **Normalisation.** Each stamp sums to 1.000000 over its 1089 samples. The model is an *effective* PSF: its value
  at an offset is the fraction of the source flux collected by a native pixel centred at that offset. With the
  sum-to-one normalisation on the fine grid, **the fraction per native pixel is 25 x the stamp value**: summing
  every fifth sample gives 0.0400 on average, and the effective number of pixels
  $N_\mathrm{eff} = (\sum_j P_j)^2 / \sum_j P_j^2$ computed that way and averaged over the 25 sub-pixel phases
  reproduces the `NEFF_MEAN` column to 0.05 % (0.3 % for detector 3). A point source of flux $F_\nu$ at detector
  position $(x_\star, y_\star)$ therefore adds

  $$ I_j = \frac{F_\nu}{\Omega_j}\; 25\, E\big(5(x_j - x_\star) + 16,\; 5(y_j - y_\star) + 16\big) $$

  to pixel $j$, with $E$ the stamp interpolated at fractional sample indices and $\Omega_j$ the pixel solid angle.
  No further pixel integration must be applied: the pixel response is already inside.
- **The PSF is badly undersampled.** Full width at half maximum measured on the stamps, median over zones (x cut,
  y cut): D1 7.1, 6.6; D2 7.1, 6.5; D3 6.7, 6.6; D4 7.4, 7.2; D5 7.6, 7.3; D6 7.8, 7.6 arcsec, i.e. **1.08 to 1.25
  pixels**. A source centred on a pixel puts about 70 % of its flux in that pixel (detector 3). $N_\mathrm{eff}$
  (median over zones): 3.40, 3.34, 3.32, 4.51, 4.47, 4.90 pixels for D1 to D6.
- **Header `PSF_FWHM`** is 7.53, 7.46, 7.45, 8.67, 8.63, 9.04 arcsec for D1 to D6, larger than the direct
  measurement. It equals the Gaussian-equivalent width of the median $N_\mathrm{eff}$,
  $6.15'' \times 2\sqrt{2\ln 2}\,\sqrt{N_\mathrm{eff}/4\pi}$, to within 0.002 arcsec for all six detectors. This
  is my inference, not a documented definition.
- **It varies across the detector.** Zone-to-zone range of the width: about ±0.4 to ±0.9 arcsec; $N_\mathrm{eff}$
  ranges 3.19 to 3.58 (D1), 3.05 to 3.89 (D3), 4.64 to 5.47 (D6). The largest absolute difference between a zone
  stamp and the median stamp is 3 to 9 % of the peak for a typical zone and 7 to 27 % at worst. The zone must be
  selected from the detector position (or interpolated between zones).
- **It does not vary with time in the files.** The `EPSF` table is byte-identical in the three exposures of each
  detector (early DR1, late DR1, QR3), and `PSF_FWHM` is the same in all headers of a detector. It is a static
  calibration copied into every file, built from star stacks over many exposures (documentation, ES §4.2.3, which
  reports the PSF stable in time). Reading it once per detector is enough, and it need not be downloaded with
  every cut-out.
- **Limits.** The stamp is truncated at ±3.3 pixels and normalised to one inside: 1.4 to 2.2 % of the stamp flux
  lies in its outer ring, and whatever lies beyond is not represented. The sum over native pixels changes with the
  sub-pixel phase with a scatter of 0.5 to 1.0 % (2.5 % for detector 3), so sampled stamps conserve flux only to
  that level. The stamp centroid is offset from the central sample by −0.03 to −0.06 pixel in x (about −0.2 to
  −0.4 arcsec) on every detector, and by less than 0.03 pixel in y. 0.1 to 16 % of samples are slightly negative
  (at worst −1.2 x 10⁻³ in stamp units, detector 1, against a peak near 0.03).
- The wings matter for bright stars: source masks extend far beyond the stamp, and several ghost
  families exist (documentation, ES §2.3).

## 9. Pixel scale, orientation, solid angle (measured, F3, C18, H426)

| Detector | Set | Exposure (OBSID) | MJD | x, y on detector | Scale x, y [arcsec] | PA of +y [deg] | Pixel area [arcsec²] |
|---|---|---|---|---|---|---|---|
| 1 | dr1 | 2025W22_1B_0223_1 | 60822.289 | 1337, 1029 | 6.151, 6.150 | 216.8 | 37.81 |
| 1 | dr1 | 2025W50_1A_0506_2 | 61019.259 | 1667, 878 | 6.142, 6.146 | 47.1 | 37.73 |
| 1 | qr3 | 2026W22_2A_0140_4 | 61189.338 | 541, 141 | 6.147, 6.133 | 214.6 | 37.67 |
| 2 | dr1 | 2025W20_2D_0176_1 | 60811.555 | 1638, 598 | 6.124, 6.137 | 223.7 | 37.58 |
| 2 | dr1 | 2025W51_1A_0726_1 | 61027.405 | 1982, 1421 | 6.147, 6.157 | 38.8 | 37.85 |
| 2 | qr3 | 2026W21_2A_0386_2 | 61183.838 | 723, 1522 | 6.145, 6.159 | 221.1 | 37.84 |
| 3 | dr1 | 2025W19_2B_0346_1 | 60805.712 | 991, 190 | 6.136, 6.133 | 228.1 | 37.61 |
| 3 | dr1 | 2025W52_1A_0285_2 | 61032.431 | 1330, 1961 | 6.191, 6.182 | 33.6 | 38.23 |
| 3 | qr3 | 2026W23_2A_0336_1 | 61197.348 | 208, 1080 | 6.144, 6.150 | 226.0 | 37.77 |
| 4 | dr1 | 2025W22_1B_0223_1 | 60822.289 | 1340, 1017 | 6.157, 6.156 | 216.9 | 37.88 |
| 4 | dr1 | 2025W50_1A_0506_2 | 61019.259 | 1670, 865 | 6.147, 6.152 | 47.2 | 37.80 |
| 4 | qr3 | 2026W22_2A_0140_4 | 61189.338 | 544, 131 | 6.152, 6.139 | 214.7 | 37.73 |
| 5 | dr1 | 2025W20_2D_0176_1 | 60811.555 | 1637, 585 | 6.130, 6.143 | 223.9 | 37.65 |
| 5 | dr1 | 2025W51_1A_0726_1 | 61027.405 | 1985, 1406 | 6.154, 6.163 | 39.1 | 37.92 |
| 5 | qr3 | 2026W21_2A_0386_2 | 61183.838 | 728, 1513 | 6.151, 6.164 | 221.4 | 37.91 |
| 6 | dr1 | 2025W19_2B_0346_1 | 60805.712 | 989, 179 | 6.143, 6.140 | 228.2 | 37.69 |
| 6 | dr1 | 2025W52_1A_0285_2 | 61032.431 | 1331, 1948 | 6.201, 6.185 | 33.7 | 38.30 |
| 6 | qr3 | 2026W23_2A_0336_1 | 61197.348 | 208, 1070 | 6.150, 6.155 | 226.1 | 37.84 |
| 3 | dr1 (full frame, at its centre) | 2025W19_2B_0346_1 | 60805.712 | 1020, 1020 | 6.158, 6.152 | 226.7 | 37.85 |

("x, y on detector" is where the cell centre falls; scale, PA and area are local values at the centre of each file,
from finite differences of the WCS including SIP.)

- **Pixel scale**: 6.12 to 6.20 arcsec depending on the position on the detector; 6.15 is a good nominal value.
  Frame size 2040 x 6.15 arcsec = 3.485 deg.
- **Pixel solid angle varies by 2.4 % across a frame** (detector 3: 37.45 arcsec² in one corner, 38.35 in the
  opposite one, median 37.85; header `OMEGA_MEDIAN = 37.86`, `OMEGA_STDDEV = 0.20`). At the cell centre it ranges
  from 37.43 to 38.48 arcsec² over the 426 exposures (measured, H426). Because IMAGE is a surface brightness, a
  point-source model must multiply by the *local* solid angle; using the nominal one is a 1 to 3 % flux error that
  depends on where the source falls on the detector. The documentation's own point-source calibration uses a
  detector-average solid angle for the wavelength on the prediction side and the local one on the measurement
  side (ES §4.2.1); the exact convention deserves a check against a calibration star (open question).
  A solid-angle map per detector exists as a calibration file (`solid_angle_pixel`, ES §4.3.4; not downloaded).
- **Parity**: all 19 files have the standard sky parity (north up means east left; negative Jacobian determinant),
  for both the short-wave and the mid-wave detectors.
- **Orientation**: the position angle of the +y axis takes two families, 180 deg apart, following `SPS_EPA`:
  **33.6 to 49.4 deg** for `SPS_EPA = 0` (122 exposures) and **214.6 to 230.9 deg** for `SPS_EPA = 180`
  (304 exposures) (measured, H426). Among the 18 samples: 33.6 to 47.2 and 214.6 to 228.2 deg. Within one frame the
  local PA changes by about ±3 deg from corner to corner (distortion plus projection). The first-year DR1 data have
  both families (the two "surveys" of the year, documentation ES §2.2); all QR3 exposures of this cell are in the
  180 family. Since wavelength runs along −y, the dispersion direction on the sky also flips by 180 deg between the
  two families.

## 10. Coverage of the cell centre and the spectrum it gives (measured, H426 + CAL)

Pixel position of (214.20, +52.80) from each header WCS, wavelength from the `CWAVE` map at that pixel
(`results/coverage_all_exposures.csv`):

| Detector | Exposures (DR1 + QR3) | λ at the cell centre, min to max [µm] | Detector range [µm] | Median step between sorted wavelengths [nm] | Largest gap [nm] | Median bandwidth [nm] | Step / bandwidth |
|---|---|---|---|---|---|---|---|
| 1 | 47 + 21 = 68 | 0.739 to 1.112 | 0.735 to 1.127 | 7.5 | 11.0 | 22.7 | 0.33 |
| 2 | 49 + 21 = 70 | 1.086 to 1.659 | 1.085 to 1.668 | 6.9 | 23.2 | 32.4 | 0.21 |
| 3 | 35 + 39 = 74 | 1.643 to 2.410 | 1.616 to 2.440 | 8.2 | 34.1 | 49.0 | 0.17 |
| 4 | 46 + 21 = 67 | 2.415 to 3.815 | 2.395 to 3.867 | 28.7 | 41.7 | 87.4 | 0.33 |
| 5 | 49 + 21 = 70 | 3.802 to 4.436 | 3.798 to 4.446 | 8.0 | 23.9 | 36.7 | 0.22 |
| 6 | 36 + 40 = 76 | 4.412 to 5.001 | 4.401 to 5.025 | 5.9 | 23.2 | 36.4 | 0.16 |

- **425 exposures** place the cell centre on a detector (426 minus the false positive). Every exposure is a
  distinct pointing for its detector; each of the 214 pointings contributes two detectors.
- The wavelengths at the fixed sky position are spread over **the whole range of every detector**, with a median
  spacing of 0.16 to 0.33 of the local bandwidth and no gap larger than about 0.7 bandwidth. This is the spectrum:
  about 70 samples per detector, 425 in total from 0.74 to 5.0 µm, oversampling the resolution by 3 to 6. With DR1
  alone the spacing is 0.25 to 0.44 bandwidth; QR3 alone 0.35 to 0.95.
- All exposures are 113.58 s. Spread in time over three seasons within 14 months, so variable sources and the
  changing zodiacal light (viewing geometry) differ between samples of neighbouring wavelength.
- Consequence for a small cell: a neighbouring sky position 1 arcmin away along the dispersion direction
  (10 rows) is observed 2 to 9 nm away in wavelength in the same exposure. Position on the sky and wavelength are
  tied together within an exposure; only the stack of exposures separates them.

## 11. Calibration, accuracy and known problems (documentation)

- **Absolute calibration**: gain matrix = wavelength-dependent gain from about 54 000 measurements of 17 CALSPEC
  primary standard stars, divided by a flat field derived from the sky itself; dark current fitted at the same
  time. Stated accuracy: better than 1 % relative to the reference spectra for the great majority of channels, with
  the systematic uncertainty of the standards themselves estimated at 1 % or less (ES §4.2.1). Pixels near the
  dichroic edge (long-wavelength end of detector 3, short-wavelength end of detector 4) have higher noise and a more
  uncertain calibration (ES §2.4).
- **DR1 and QR3 go together**; do not mix with QR1/QR2, whose gains and PSF differ (a per-pixel flux-correction
  file exists for QR2) (ES §2.1, §4.3.4; OV).
- **Astrometry**: fine solution against Gaia DR3 with proper motions, per detector and exposure, distortion refit
  each time; `FINAST = 0` means good; described as sub-arcsecond (ES §3.2.8). Not verified here against a catalogue.
- **Non-linearity**: saturation effects expected from about AB 11.3 to 11.7 (detectors 1 to 4), 10.2 (5), 9.75 (6)
  (ES §4.2.1, Table 25, a pre-launch model).
- **Known artefacts** (ES §2.3): frame-edge ghosts, linear ghosts from bright sources above or below the detector,
  a 10 arcmin dichroic ghost disc (detectors 3 to 6), an "8 degree" stray-light ghost (detectors 2 to 6), Moon
  stray light at the left or right edge (detectors 1, 4, 5, 6), extended cosmic-ray signatures and snowballs, a
  cosmic-ray-induced diffuse glow (strongest in detectors 1 and 2), three kinds of electrical crosstalk (two of
  them flagged in this pipeline), persistence. Atmospheric features: the helium line at 1.083 µm (detectors 1 and
  2, with weak spectral leaks near 0.84, 1.25 and 1.49 µm), auroral lines, other lines at 0.78, 0.84, 0.93, 1.13,
  1.81, 2.63, 2.75, 4.03 and 4.64 µm, shuttle glow near 2.9 and 4.5 µm, about 1 % of exposures with diffuse
  transients, and satellite streaks (faint ones may be unflagged). None of the atmospheric features is subtracted
  from IMAGE or included in ZODI (ES §4.3.3). A list of badly contaminated images is kept at
  <https://spherex.caltech.edu/page/anomalyimages> (not consulted).
- **Deep-field or channel products**: an all-sky cube in 102 channels exists (OV); not relevant to per-exposure
  fitting.

## 12. What a loader must do, in order

1. **Find the files**: query `spherex.plane` joined to `spherex.artifact` with `CONTAINS(POINT('ICRS', ra, dec),
   p.poly) = 1`; keep `uri`, detector, time. Use collections `spherex_dr1` and `spherex_qr3` together. Do not
   construct file names by hand.
2. **Fetch** either the full file (IRSA or S3) or a cut-out (`?center=RA,Dec&size=deg`, IRSA only). Fetch once per
   detector the calibration maps `spectral_wcs_D{n}` (and, for a model-based variance, `abs_gain_matrix_D{n}`,
   `dark_D{n}`, `readnoise_pars_D{n}`). Names and versions come from the DataLink document of any exposure.
3. **Open with `torchfits`** by extension name, not index: `IMAGE`, `FLAGS`, `VARIANCE`, `ZODI`, `EPSF`,
   `WCS-WAVE`. FLAGS may be compressed (full file) or not (cut-out); both read as int32.
4. **Read the header of `IMAGE`** and reject on `L2DQAFLG != 'Pass'` or `FINAST != 0`; record `DETECTOR`, `OBSID`,
   `MJD-AVG`, `XPOSURE`, `SPS_EPA`, `AURORA_CONT`, `SHUTTLE_GLOW_CONT`, `HE_AG_AMPL` (detectors 1 and 2).
5. **Build the celestial WCS** from the primary (unsuffixed) cards: TAN + PC matrix + third-order SIP *including
   the constant and linear terms*, forward (`A`, `B`) and inverse (`AP`, `BP`). Ignore the cards suffixed `A` and
   `W` here, and cards whose names contain a space.
6. **Recover detector coordinates** of the cut-out from `CRPIX1W/2W` (or `CRPIX1A/2A`); assert the offsets are
   integers and that the cut-out fits in 0..2039.
7. **Attach wavelength and bandwidth per pixel** from `CWAVE` and `CBAND` at the detector coordinates (fallback:
   bilinear `WCS-WAVE` lookup, good to about 1 nm outside the dichroic corners). Treat every row as its own band.
8. **Compute the pixel solid angle** per pixel from the WCS Jacobian (or the `solid_angle_pixel` map) and carry it
   with the data; needed to turn point-source fluxes into surface brightness.
9. **Build the mask**: drop `(FLAGS & ~SOURCE) != 0` and non-finite IMAGE or VARIANCE; keep the SOURCE bit as a
   separate boolean plane. Take bit values from the `MSKM*` header cards, not from constants.
10. **Background**: keep IMAGE as it is (zodiacal light included) and pass ZODI as a template; plan for a free
    smooth term per exposure on top of it, and for the helium line in detectors 1 and 2 near 1.083 µm (or exclude
    rows with |λ − 1.083 µm| less than about one bandwidth to start with).
11. **Noise**: do not use VARIANCE directly as weights. Either evaluate
    $\mathrm{Var} = G^2[\sigma_\mathrm{read}^2 + 1.2\,(M/G + D)/T]$ with $M$ the model image, or fit
    $\mathrm{Var} = a + b\,I$ per exposure on good pixels and evaluate it on the model. Keep VARIANCE for
    validation and for flagged-pixel diagnostics. Add a robust tail (section 6.5).
12. **PSF**: read `EPSF` once per detector; pick the zone from the detector position of the source
    (`row = BINY * nx + BINX`), multiply the stamp by 25, interpolate at the sub-pixel offset, sample on native
    pixels without further pixel integration.
13. **Units**: IMAGE in MJy/sr; convert a flux density with $I = F_\nu/\Omega$,
    $F_\nu[\mu\mathrm{Jy}] = 23.504\,I[\mathrm{MJy/sr}]\,\Omega[\mathrm{arcsec}^2]$.

## 13. Open questions and risks

1. **Variance coupled to the data** (6.4): the largest practical risk for a likelihood fit; needs a model-based
   variance. The remedy was shown to remove the skew, but an end-to-end bias test on a fitted flux was not done.
2. **Read-noise file units** (6.3): `READNOISE-2` matches a variance in (electron/s)² at 0.89, contrary to the
   documented "electrons"; `READNOISE-1` not understood. Checked on detector 3 only. The gain, dark and read-noise
   check was not repeated on the other five detectors.
3. **Point-source convention and solid angle** (9): local versus detector-average solid angle in the calibration;
   a 1 to 3 % effect. Needs a test on a calibration star or a comparison with the IRSA spectrophotometry tool.
4. **ePSF limits** (8): truncated at ±3.3 pixels, flux conservation under native sampling only to 0.5 to 2.5 %,
   a −0.03 to −0.06 pixel centroid offset in x, zones are piecewise constant (interpolation between zones is not
   specified). Chromatic change of the PSF inside a zone is folded into the zone average.
5. **Bandpass**: a pixel is not a delta function in wavelength; bandwidth is 2.5 to 3 % of the wavelength for
   detectors 1 to 4 and 0.8 to 0.9 % for 5 and 6. The transmission curves are a separate product in detector
   orientation (SC); not downloaded, not checked against `CBAND`. A continuous-sky model with spectral structure
   needs them.
6. **Helium line, aurora, shuttle glow**: in IMAGE, not in ZODI. Detector 1 and 2 rows near 1.083 µm can be 4 times
   the zodiacal level; 26 of 70 detector 5 exposures here have the shuttle-glow flag; 11 of 68 detector 1 exposures
   the aurora flag. The templates were not downloaded; how well `HE_AG_*` removes the line was not tested.
7. **OUTLIER and HALO flags** (7): dropping OUTLIER may remove real uncatalogued sources; keeping HALO may let
   cosmic-ray wings in. Unflagged 5 σ outliers remain at the 3 x 10⁻⁴ level, mostly negative in detectors 4 to 6.
8. **SIP with constant and linear terms** (3.1): must be supported by the torchsky WCS code; not tested against
   torchsky here (only `astropy.wcs` was used, as an oracle).
9. **Sky structure against noise**: ratio A exceeds ratio B by up to 10 %, and adjacent-pixel correlations are
   0.02 to 0.12. Whether this is confusion from faint sources, background residual, or inter-pixel capacitance was
   not separated.
10. **Astrometric accuracy** was not measured against Gaia; `FINAST = 0` for all files is the only evidence.
11. **Persistence, ghosts, crosstalk**: flagged by models (documentation); no case was inspected. The sample has
    no GHOST or GHOST_EXT pixel, so those flags are untested.
12. **Sample size**: 18 cut-outs of one field at high ecliptic latitude and one full frame of one detector. Flag
    fractions and sky levels will differ at low Galactic or ecliptic latitude. The `spherex_dr1_deep` and
    `spherex_qr3_deep` collections were not examined (no coverage here).
13. **Time-variable zodiacal light**: ZODI is recomputed per exposure, and its ratio to IMAGE varies from 0.75 to
    0.92 across the sample; the residual pedestal is not a constant of the field.
14. Two exposures have `SPS_FLAGS = 'all_sky,downlink'` and eight have `OBS_IN_SBAND = 'True'` (observed during a
    radio transmission); whether these deserve exclusion is not documented in what I read.
15. The S3 route was verified only by an anonymous HEAD request, not by a download; the cut-out service is on the
    IRSA address only.

## 14. Queries and downloads

`S` is a working directory. No credentials; generic user agent.

```sh
S=./spherex; mkdir -p $S/tap $S/data
UA="curl-generic-client/1.0"
TAP=https://irsa.ipac.caltech.edu/TAP/sync

# 1. TAP queries (CSV)
curl -sS -L -A "$UA" -o $S/tap/columns.csv --get $TAP --data-urlencode "FORMAT=CSV" \
  --data-urlencode "QUERY=SELECT column_name, datatype, unit, description FROM TAP_SCHEMA.columns WHERE table_name='spherex.obscore'"
curl -sS -L -A "$UA" -o $S/tap/counts_by_collection_band.csv --get $TAP --data-urlencode "FORMAT=CSV" \
  --data-urlencode "QUERY=SELECT obs_collection, energy_bandpassname, dataproduct_type, calib_level, COUNT(*) AS n, MIN(t_min) AS tmin, MAX(t_max) AS tmax FROM spherex.obscore WHERE CONTAINS(POINT('ICRS',214.20,52.80),s_region)=1 GROUP BY obs_collection, energy_bandpassname, dataproduct_type, calib_level ORDER BY obs_collection, energy_bandpassname"
curl -sS -L -A "$UA" -o $S/tap/covering_all.csv --get $TAP --data-urlencode "FORMAT=CSV" \
  --data-urlencode "QUERY=SELECT * FROM spherex.obscore WHERE CONTAINS(POINT('ICRS',214.20,52.80),s_region)=1 ORDER BY obs_collection, energy_bandpassname, t_min"
curl -sS -L -A "$UA" -o $S/tap/covering_artifacts.csv --get $TAP --data-urlencode "FORMAT=CSV" \
  --data-urlencode "QUERY=SELECT p.obs_publisher_did, p.energy_bandpassname, p.time_bounds_lower, p.time_exposure, p.quality_flag, p.metrics_background, p.metrics_backgroundstddev, p.provenance_version, p.provenance_runid, a.uri, a.producttype, a.contentlength FROM spherex.plane p JOIN spherex.artifact a ON a.planeid = p.planeid WHERE CONTAINS(POINT('ICRS',214.20,52.80),p.poly)=1 ORDER BY p.energy_bandpassname, p.time_bounds_lower"
curl -sS -L -A "$UA" -o $S/tap/collections_all.csv --get $TAP --data-urlencode "FORMAT=CSV" \
  --data-urlencode "QUERY=SELECT obs_collection, COUNT(*) AS n, MIN(t_min) AS tmin, MAX(t_max) AS tmax FROM spherex.obscore GROUP BY obs_collection"
curl -sS -L -A "$UA" -o $S/tap/datalink_example.xml \
  "https://irsa.ipac.caltech.edu/datalink/links/spherex?ID=ivo://irsa.ipac/spherex_dr1?2025W22_1B_0223_1/D1"

# 2. Downloads: one line per file, a cut-out or a full frame (the header fetches add: -r 0-34559)
curl -sS -L -A "$UA" -o "$S/data/cut_level2_2025W19_2B_0346_1D3_spx_l2b-v27-2026-198.fits" \
  "https://irsa.ipac.caltech.edu/ibe/data/spherex/dr1/level2/2025W19_2B/l2b-v27-2026-198/3/level2_2025W19_2B_0346_1D3_spx_l2b-v27-2026-198.fits?center=214.2,52.8&size=0.25"
curl -sS -L -A "$UA" -o "$S/data/full_level2_2025W19_2B_0346_1D3_spx_l2b-v27-2026-198.fits" \
  "https://irsa.ipac.caltech.edu/ibe/data/spherex/dr1/level2/2025W19_2B/l2b-v27-2026-198/3/level2_2025W19_2B_0346_1D3_spx_l2b-v27-2026-198.fits"
```

## 15. Not done or not verified

- I did not read the helium, aurora, shuttle-glow, solid-angle, non-functional or dichroic calibration files, nor
  the transmission curves.
- The variance model was checked with calibration files for detector 3 only; for the other detectors only the
  linear relation between VARIANCE and IMAGE was measured.
- No comparison against an external catalogue (astrometry, photometry) was made.
- The official tutorials (IRSA Python notebooks) were not read; flag recommendations above are my reading of the
  supplement's flag table, not an official "bad pixel" list.
- The explanatory supplement was read from the local text extraction, sections 2.1 to 2.4, 3.2.3 to 3.2.5, 3.2.9 to
  3.2.12, 4.1, 4.2.1, 4.2.3, 4.3.1, 4.3.3 and 4.3.4; other sections (non-linearity, persistence details,
  photometry, mosaics, the header example in the appendix) were skimmed or not read.
- Nothing was tested with torchsky itself; no library code was written.
