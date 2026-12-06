| Metric | Value |
|---|---|
| Classes | 263 |
| Test clips | 661 |
| Top-1 accuracy | **95.9%** |
| Top-5 accuracy | 99.2% |
| Macro precision / recall / F1 | 0.964 / 0.960 / 0.956 |
| Parameters | 680,135 |
| Model size (ONNX) | 2.6 MB |
| CPU inference per clip | 0.8 ms (onnxruntime) |

| Category | Test accuracy |
|---|---|
| Electronics | 100.0% |
| Jobs | 100.0% |
| Transport | 100.0% |
| Society | 100.0% |
| Custom (Hukum) | 100.0% |
| People | 98.7% |
| Days & time | 97.6% |
| Adjectives | 97.2% |
| Places | 96.5% |
| Animals | 96.0% |
| Pronouns | 95.8% |
| Greetings | 95.7% |
| Seasons | 91.7% |
| Clothes | 90.0% |
| Home | 87.0% |
| Colours | 84.8% |

Most frequent mistakes (true -> predicted):

- Green -> Hello (3x)
- Dress -> Clothing (2x)
- short -> Soldier (1x)
- narrow -> Week (1x)
- good -> Blue (1x)
- Fish -> Boat (1x)
- Clothing -> Dress (1x)
- Brown -> Doctor (1x)
- Pink -> Red (1x)
- Saturday -> Sunday (1x)
- Good Morning -> Beautiful (1x)
- Pleased -> Restaurant (1x)
