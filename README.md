# Mmath

Mmath is a single‑header 4x4 matrix math library written in C, inspired by the extraordinary stb libraries (https://github.com/nothings/stb ).  
It provides 4x4 matrix and vector operations with optional SSE‑accelerated code paths.

## Features

- Header‑only design
- Pure C API (usable in C and C++)
- Matrix operations: multiply, invert, transpose rotation matrices, projection matrices and more.
- Vector and matrix helpers
- Optional SSE intrinsics (`VECTORIZED_CODE`)
- No external dependencies

## Integration

Mmath follows the stb‑style single‑header pattern. Just download and include the mmath.h header file.

### Implementation (in exactly one `.c` file)

```c
#define MMATH_IMPLEMENTATION
#include "mmath.h"
```

### Optional: enable SSE intrinsics
```c
#define VECTORIZED_CODE
#define MMATH_IMPLEMENTATION
#include "mmath.h"
```
### Include normally everywhere else
```c
#include "mmath.h"
```

### Contributions, improvements, and suggestions are always appreciated.
### Feel free to open issues or submit pull requests.








