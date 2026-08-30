//#define VECTORIZED_CODE
#define MMATH_IMPLEMENTATION
#include "Mmath.h"

#include <stdio.h>
#include <time.h>

#define samples            (100)
#define iterations         (1000000)

int main() {

    /* Init Values. */
    mat4x4 test_m = {
        .m[0] = { 1.23f, 4.1f, 2.1f, 0.f },
        .m[1] = { 3.87f, 5.11f, 1.65f, 0.f },
        .m[2] = { 0.f, 1.f, 0.f, 0.f },
        .m[3] = { 0.12f, 2.31f, 0.22f, 1.f },
    };
    mat4x4 persp = perspectiveMatrix(45.f, 1250 / 1230.f, 1.f, 1000.f);

    float average = 0.f;
    for (int j = 0; j < samples; j++) {
        clock_t start = clock(), diff;

        for (int i = 0; i < iterations; i++) {
            /* functions to be tested for performance. */
            matMulMat(test_m, persp);
        }

        diff = clock() - start;
        float secs = (float)diff / CLOCKS_PER_SEC;
        printf("%f secs\n", secs);
        average += secs;
    }

    printf("Average execution time: %f\n", average / samples);

	return 0;
}