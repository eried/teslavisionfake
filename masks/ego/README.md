# Optional painted ego-car masks

If the automatic hood/body mask is too tight or too loose, paint a black-on-white PNG for each camera and save it here:

- `front.png`
- `back.png`
- `left_repeater.png`
- `right_repeater.png`
- `left_pillar.png`
- `right_pillar.png`

White = keep (used for reconstruction). Black = ignore (your car). The pipeline resizes the PNG to each frame. A rough paint in Paint or GIMP is enough.
