# Data

Nothing in this folder is committed except this file. Photos belong to the
partner roastery and stay out of a public repo.

Expected layout:

```
data/
  photos/<lot_id>/IMG_0001.jpg      raw rig photos, one folder per lot
  crops/<lot_id>/IMG_0001_bean000.png   made by beantrace-crop
  labels.csv                        one row per crop: path,label,species,lot_id
```

`path` in `labels.csv` is relative to the `data/` folder. Valid `label`
values are listed in `src/beantrace/classes.py`.
