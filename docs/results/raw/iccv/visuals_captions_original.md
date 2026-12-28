# Visual examples

Scene rule (fixed before looking at any image): for each dataset, at its largest view count, the scene with the median honest-pose gap (reference/COLMAP poses + VGGT init minus VGGT poses, PSNR, test poses refined; lower median for an even count) and the scene with the largest gap. Test view: the middle of the scene's test list. PSNR per tile is that image's score from results.json.

## llff / room (median gap at 9 views: +1.19 dB)
- panels/llff_room_3v.jpg: view DJI_20200226_143926_241; COLMAP poses 18.98 dB, VGGT poses 18.56 dB
- panels/llff_room_6v.jpg: view DJI_20200226_143926_241; COLMAP poses 17.90 dB, VGGT poses 19.23 dB
- panels/llff_room_9v.jpg: view DJI_20200226_143926_241; COLMAP poses 22.32 dB, VGGT poses 21.51 dB
- videos: llff_room_9v.mp4: 96 frames

## llff / fern (largest gap at 9 views: +2.19 dB)
- panels/llff_fern_3v.jpg: view IMG_4034; COLMAP poses 19.60 dB, VGGT poses 19.52 dB
- panels/llff_fern_6v.jpg: view IMG_4034; COLMAP poses 21.91 dB, VGGT poses 20.69 dB
- panels/llff_fern_9v.jpg: view IMG_4034; COLMAP poses 24.93 dB, VGGT poses 22.93 dB
- videos: llff_fern_9v.mp4: 96 frames

## mipnerf360 / garden (median gap at 24 views: +1.81 dB)
- panels/mipnerf360_garden_12v.jpg: view DSC08052; COLMAP poses 20.49 dB, VGGT poses 19.34 dB
- panels/mipnerf360_garden_24v.jpg: view DSC08052; COLMAP poses 27.19 dB, VGGT poses 24.98 dB
- videos: mipnerf360_garden_24v.mp4: 96 frames

## mipnerf360 / stump (largest gap at 24 views: +2.49 dB)
- panels/mipnerf360_stump_12v.jpg: view _DSC9277; COLMAP poses 17.80 dB, VGGT poses 17.39 dB
- panels/mipnerf360_stump_24v.jpg: view _DSC9277; COLMAP poses 22.14 dB, VGGT poses 19.99 dB
- videos: mipnerf360_stump_24v.mp4: 96 frames

## dtu / scan38 (median gap at 9 views: +2.07 dB)
- panels/dtu_scan38_3v.jpg: view 000029; reference poses 18.73 dB, VGGT poses 19.92 dB
- panels/dtu_scan38_6v.jpg: view 000029; reference poses 22.24 dB, VGGT poses 19.48 dB
- panels/dtu_scan38_9v.jpg: view 000029; reference poses 23.48 dB, VGGT poses 19.97 dB
- videos: dtu_scan38_9v.mp4: 96 frames

## dtu / scan55 (largest gap at 9 views: +3.21 dB)
- panels/dtu_scan55_3v.jpg: view 000029; reference poses 18.91 dB, VGGT poses 18.93 dB
- panels/dtu_scan55_6v.jpg: view 000029; reference poses 21.21 dB, VGGT poses 20.83 dB
- panels/dtu_scan55_9v.jpg: view 000029; reference poses 24.44 dB, VGGT poses 22.94 dB
- videos: dtu_scan55_9v.mp4: 96 frames

## Pose noise examples (extra runs; same scene rule, median-gap scene only)

- panels/noise_llff_room_9v.jpg: view DJI_20200226_143926_241, training poses with known rotation error
- panels/noise_mipnerf360_garden_24v.jpg: view DSC08052, training poses with known rotation error
