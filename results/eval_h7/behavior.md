# H7: T4 ↔ T8 지시문 맞바꿔 평가 (각 50회, seed 100000~100049)

drawer = 위 서랍 5cm 넘게 엶, lift = 가운데 그릇 3cm 넘게 들림, stack = 끝에 가운데 그릇이 뒤 그릇 위, bowl moved = 그릇 2cm 넘게 움직임

```
eval_50k                     T4 scene | instr: Open the top drawer of the cabinet | n=50  drawer 50  lift  0  stack  0  bowl moved  0
eval_50k                     T8 scene | instr: Stack the black bowl in the middle | n=50  drawer  0  lift 46  stack 32  bowl moved 50
eval_h7_50k                  T4 scene | instr: Stack the black bowl in the middle | n=50  drawer  0  lift  0  stack  0  bowl moved  0
eval_h7_50k                  T8 scene | instr: Open the top drawer of the cabinet | n=50  drawer  0  lift  0  stack  0  bowl moved  0
eval_vision                  T4 scene | instr: Open the top drawer of the cabinet | n=50  drawer 50  lift  0  stack  0  bowl moved  0
eval_vision                  T8 scene | instr: Stack the black bowl in the middle | n=50  drawer  0  lift  1  stack  0  bowl moved 20
eval_h7_vision               T4 scene | instr: Stack the black bowl in the middle | n=50  drawer  0  lift  0  stack  0  bowl moved  0
eval_h7_vision               T8 scene | instr: Open the top drawer of the cabinet | n=50  drawer  0  lift  0  stack  0  bowl moved  0
```
