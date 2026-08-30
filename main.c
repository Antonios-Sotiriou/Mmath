//#define VECTORIZED_CODE
#define MMATH_IMPLEMENTATION
#include "Mmath.h"

#include <stdio.h>
#include <time.h>

#define samples            (100)
#define iterations         (1000000)

int main() {

    /* Init Values. */
    vec4 P = { 1.23f, 4.1f, 2.1f, 0.f };
    vec4 T = { 3.87f, 5.11f, 1.65f, 0.f };
    vec4 Up = { 0.f, 1.f, 0.f, 0.f };
    mat4x4 mat = pointAtMatrix(P, T, Up);

    float average = 0.f;
    for (int j = 0; j < samples; j++) {
        clock_t start = clock(), diff;

        for (int i = 0; i < iterations; i++) {
            /* functions to be tested for performance. */
            matMulMat(mat, identityMatrix());
        }

        diff = clock() - start;
        float secs = (float)diff / CLOCKS_PER_SEC;
        printf("%f secs\n", secs);
        average += secs;
    }

    printf("Average execution time: %f\n", average / samples);

	return 0;
}