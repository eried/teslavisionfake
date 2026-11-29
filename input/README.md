# Drop TeslaCam clips here

Copy one short driving segment (20–60 seconds is plenty for a first try) from the USB drive into this folder. A typical SavedClips event looks like:

```
2025-06-01_14-22-10-front.mp4
2025-06-01_14-22-10-back.mp4
2025-06-01_14-22-10-left_repeater.mp4
2025-06-01_14-22-10-right_repeater.mp4
2025-06-01_14-22-10-left_pillar.mp4
2025-06-01_14-22-10-right_pillar.mp4
```

You can also drop a whole `TeslaCam` / `SavedClips` folder here. The ingest stage finds the files recursively.

If a filename is unusual and is not recognised, edit `cameras.yaml` in the project root.
