# Photo protocol: photographing rock for Granulo

How to take photos that Granulo can measure well. It is written for the people who take them. A one-page checklist is at the end.

> **Safety first.** Follow your site's rules for working near muckpiles and loading equipment. Never stand on or under
> an unstable face, keep out of the reach of loaders and trucks, and agree with the operator before you go near the
> pile. No photo is worth an incident: a wider shot from a safe place is always better than a close-up taken in
> danger.

## What you need

- **Two scale balls**, 0.25 m in diameter, matte fluorescent **magenta** (or blue). Matte, because glossy balls show
  glare; magenta or blue, because orange is easily confused with high-visibility clothing. Fill them with sand so they
  do not roll. The diameter and colour are site settings, so other balls work too; tell the app which ones you use.
- **A camera or phone** with at least 12 megapixels. Use the main (1x) lens, not digital zoom or wide-angle mode, and
  keep the photo's original file: Granulo reads the time and lens from it.
- Optional: a rod or board of known length, or printed ArUco markers, as other scale references.

## Where and when

- Photograph the **muckpile surface before loading**, and again **at the loading face as digging progresses**: the
  inside of the pile is often finer than the surface, and each new face shows a fresh sample.
- Spread the photos **across the whole pile**: left, centre and right, toe and top. The pile is measured from all its
  photos together, so they must represent all of it.
- Take **at least 5 photos per pile**, more for large ones. The app warns below 5.
- Mix two kinds of shot:
  - **close-ups** (about 3-5 m away), which resolve the fines and small fragments;
  - **wide shots** (about 10-20 m away), which capture the big fragments and boulders.
  Granulo merges them so each measures the sizes it sees best.

## Placing the scale balls

```
        far edge of the area you photograph
   ┌──────────────────────────────────────────┐
   │                    ●  ← one ball near     │
   │                         the top           │
   │                                           │
   │        rock surface you want measured     │
   │                                           │
   │        ●  ← one ball near the bottom      │
   └──────────────────────────────────────────┘
        near edge (closest to the camera)
```

- Put **one ball near the bottom** of the frame and **one near the top**, both resting **on the rock surface** you
  want measured. Two balls at different distances let Granulo measure how the scale changes with distance.
- Both balls must be **fully visible**: not hidden behind rocks, not cut by the edge of the photo, not in deep shadow.
- Each ball should be at least **40 pixels across** in the photo. If the far ball looks tiny, move it closer or step
  closer yourself.
- On an uneven or curved surface, use **three or more** references spread over the photo; with three or more the app
  also measures the scale's uncertainty.
- **Rods**: lay them across the slope, parallel to the camera. A rod pointing up the slope looks shorter than it is.

## Taking the photo

- **Hold the camera level** (horizon straight). With two balls, Granulo assumes the camera is not tilted sideways.
- **Look down at the pile**, roughly at right angles to the surface if you can; an oblique view is fine, but keep the
  horizon and the sky out of the area you want measured.
- **Fill the frame with rock.** Keep people, machines, roads and sky to the edges; you can exclude them in the app,
  but every excluded part is rock not measured.
- **Focus on the rock**, keep still, and make sure the photo is sharp when you zoom in on it.
- **Light:** diffuse light (overcast, or the sun behind you and high) is best. Avoid low sun that casts long shadows
  across the pile, strong glare, and night photos. Shadows between rocks help, but a whole area in deep shadow cannot
  be measured.
- **Do not** use filters, beauty modes, HDR "portrait" effects, or edit the photo before upload.
- Take **two or three photos** of each spot: you can upload the best one.

## Uploading

- Create a project in Granulo for the pile (for example `3480-127`), then upload the photos to it.
- Upload the **original files**, not screenshots or copies sent by messaging apps, which shrink the photo and remove
  its information.
- In the app, confirm the two balls it finds (or click them) and their diameter, accept or reject the suggested
  exclusions, and start the analysis. Review the outlines of the largest fragments: they carry most of the mass.

## Getting the most from the results

- **Sieving.** When a sample of the rock is sieved, import the result (sizes and % passing) on the project's "Data" tab.
  It is drawn on the grading chart and is the best check of the photo results, especially for fines.
- **Payload.** Import the tonnes loaded per photo location to weight the photos by tonnage.

## Bucket photos

The same pipeline measures rock in a loader bucket. Use the bucket's inner width as a known-length scale reference,
photograph the bucket square-on from the side or top, and expect better results from a model trained on bucket photos
(see `training/`).

## Checklist

- [ ] Area is safe; operator agreed.
- [ ] Two matte magenta balls (0.25 m) on the rock surface: one near the bottom, one near the top, fully visible.
- [ ] Camera level, main lens, no zoom, sharp focus.
- [ ] Frame filled with rock; people, machines and sky at the edges.
- [ ] Diffuse light, no long shadows or glare.
- [ ] At least 5 photos across the pile: close-ups and wide shots, toe and top, left to right.
- [ ] Original files uploaded to the right project.
- [ ] Sieving and payload data imported when available.
