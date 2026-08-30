/*
MIT License

Copyright (c) 2026 Antonios Sotiriou

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and /or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions :

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#ifndef MMATH_H
#define MMATH_H 1

#ifdef VECTORIZED_CODE
#include <immintrin.h>

typedef union vec4 {
    __m128 m;
    float c[4];
} vec4;

#else

typedef union vec4 {
    float c[4];
} vec4;

#endif // !VECTORIZED_CODE

typedef union {
    vec4 m[4];
} mat4x4;

mat4x4 identityMatrix(void);
mat4x4 scaleMatrix(const float scale_x, const float scale_y, const float scale_z);
mat4x4 translationMatrix(const float x, const float y, const float z);
mat4x4 rotateXMatrix(const float angle);
mat4x4 rotateYMatrix(const float angle);
mat4x4 rotateZMatrix(const float angle);
mat4x4 orthographicMatrix(const float l, const float r, const float t, const float b, const float n, const float f);
mat4x4 perspectiveMatrix(const float fov, const float aspectratio, const float zn, const float zf);
mat4x4 reperspectiveMatrix(const float fov, const float aspectratio);
mat4x4 lookAtMatrix(const vec4 P, const vec4 U, const vec4 V, const vec4 N);
mat4x4 pointAtMatrix(vec4 P, const vec4 T, const vec4 Up);
vec4 vec4Mulmat(const vec4 v, const mat4x4 m);
void setvec4Mulmat(vec4 *v, const mat4x4 m);
vec4 *vec4ArrayMulmat(vec4 vecs[], const int len, const mat4x4 m);
void setvec4ArrayMulmat(vec4 vecs[], const int len, const mat4x4 m);
mat4x4 matMulMat(const mat4x4 m1, const mat4x4 m2);
mat4x4 transposeMatrix(const mat4x4 m);
mat4x4 inverseMatrix(const mat4x4 m);
void printMat4x4(const mat4x4 m);

#ifdef MMATH_IMPLEMENTATION

#include <math.h>

#ifdef VECTORIZED_CODE // #######################################################################################
/* Usefull to inverse some values in inverseMatrix function. */
const static vec4 invmor = { -0.f, -0.f, -0.f, 0.f };

/* Identify Matrix or else Unit Matrix. */
mat4x4 identityMatrix(void) {
    return (mat4x4) {
        _mm_setr_ps(1.f, 0.f, 0.f, 0.f),
        _mm_setr_ps(0.f, 1.f, 0.f, 0.f),
        _mm_setr_ps(0.f, 0.f, 1.f, 0.f),
        _mm_setr_ps(0.f, 0.f, 0.f, 1.f)
    };
}
/* Scale Matrix. */
mat4x4 scaleMatrix(const float scale_x, const float scale_y, const float scale_z) {
    return  (mat4x4) {
        _mm_setr_ps(scale_x, 0.f, 0.f, 0.f),
        _mm_setr_ps(0.f, scale_y, 0.f, 0.f),
        _mm_setr_ps(0.f, 0.f, scale_z, 0.f),
        _mm_setr_ps(0.f, 0.f, 0.f, 1.f)
    };
}
/* Translation Matrix. */
mat4x4 translationMatrix(const float x, const float y, const float z) {
    return  (mat4x4) {
        _mm_setr_ps(1.f, 0.f, 0.f, 0.f),
        _mm_setr_ps(0.f, 1.f, 0.f, 0.f),
        _mm_setr_ps(0.f, 0.f, 1.f, 0.f),
        _mm_setr_ps(x, y, z, 1.f)
    };
}
/* Rotate Object on X axis according the world origin */
mat4x4 rotateXMatrix(const float angle) {
    const float cosa = cosf(angle);
    const float sina = sinf(angle);
    return  (mat4x4) {
        _mm_setr_ps(1.f, 0.f, 0.f, 0.f),
        _mm_setr_ps(0.f, cosa, -sina, 0.f),
        _mm_setr_ps(0.f, sina, cosa, 0.f),
        _mm_setr_ps(0.f, 0.f, 0.f, 1.f)
    };
}
/* Rotate Object on Y axis according the world origin. */
mat4x4 rotateYMatrix(const float angle) {
    const float cosa = cosf(angle);
    const float sina = sinf(angle);
    return  (mat4x4) {
        _mm_setr_ps(cosa, 0.f, -sina, 0.f),
        _mm_setr_ps(0.f, 1.f, 0.f, 0.f),
        _mm_setr_ps(sina, 0.f, cosa, 0.f),
        _mm_setr_ps(0.f, 0.f, 0.f, 1.f)
    };
}
/* Rotate Object on Z axis according the world origin */
mat4x4 rotateZMatrix(const float angle) {
    const float cosa = cosf(angle);
    const float sina = sinf(angle);
    return  (mat4x4) {
        _mm_setr_ps(cosa, sina, 0.f, 0.f),
        _mm_setr_ps(-sina, cosa, 0.f, 0.f),
        _mm_setr_ps(0.f, 0.f, 1.f, 0.f),
        _mm_setr_ps(0.f, 0.f, 0.f, 1.f)
    };
}
/* Orthographic Projection Matrix. l: left, r: right, t: top, b: bottom, n: near, f: far.*/
mat4x4 orthographicMatrix(const float l, const float r, const float t, const float b, const float n, const float f) {
    return  (mat4x4) {
        _mm_setr_ps(2.f / (r - l), 0.f, 0.f, 0.f),
        _mm_setr_ps(0.f, 2.f / (b - t), 0.f, 0.f),
        _mm_setr_ps(0.f, 0.f, 1.0f / (f - n), 0.f),
        _mm_setr_ps(((r + l) / (r - l)), ((b + t) / (b - t)), ((f + n) / (f - n)), 1.f)
    };
}
/* Perspective Projection Matrix. */
mat4x4 perspectiveMatrix(const float fov, const float aspectratio, const float zn, const float zf) {
    const float fovRadius = 1.f / tanf(fov * 0.5f / 180.0f * 3.14159f);
    return  (mat4x4) {
        _mm_setr_ps(fovRadius / aspectratio, 0.f, 0.f, 0.f),
        _mm_setr_ps(0.f, fovRadius, 0.f, 0.f),
        _mm_setr_ps(0.f, 0.f, zf / (zf - zn), 1.f),
        _mm_setr_ps(0.f, 0.f, (zf * zn) / (zn - zf), 0.f)
    };
}
/* Reverse Perspective Projection Matrix. fov: field of view, ar: aspect ratio. */
mat4x4 reperspectiveMatrix(const float fov, const float aspectratio) {
    const float fovRadius = 1.f / tanf(fov * 0.5f / 180.0f * 3.14159f);
    return  (mat4x4) {
        _mm_setr_ps(aspectratio / fovRadius, 0.f, 0.f, 0.f),
        _mm_setr_ps(0.f, 1.f / fovRadius, 0.f, 0.f),
        _mm_setr_ps(0.f, 0.f, 0.f, 0.f),
        _mm_setr_ps(0.f, 0.f, 1.f, 1.f)
    };
}
/* The Camera Matrix or as used to called the View Matrix.Returns a new 4x4 Matrix. */
mat4x4 lookAtMatrix(const vec4 P, const vec4 U, const vec4 V, const vec4 N) {
    return (mat4x4) {
        U,
        V,
        N,
        P
    };
}
/* The Point at Matrix.Takes a position P, a target point vector T, and an up vector Up and returns a matrix to point at location T. */
mat4x4 pointAtMatrix(vec4 P, const vec4 T, const vec4 Up) {
    vec4 n = {
        .m = _mm_sub_ps(P.m, T.m)
    };
    vec4 powN = {
        .m = _mm_mul_ps(n.m, n.m)
    };
    float dot_product =
        _mm_cvtss_f32(
            _mm_add_ps(
                _mm_add_ps(powN.m, _mm_shuffle_ps(powN.m, powN.m, _MM_SHUFFLE(0, 0, 0, 1))),
                _mm_shuffle_ps(powN.m, powN.m, _MM_SHUFFLE(0, 0, 0, 2))
            )
        );
    float length = sqrtf(dot_product);
    const vec4 N = {
        .m = _mm_div_ps(n.m, _mm_set_ps1(length))
    };

    vec4 u = {
        .m = _mm_sub_ps(
            _mm_mul_ps(_mm_shuffle_ps(Up.m, Up.m, _MM_SHUFFLE(0, 0, 2, 1)), _mm_shuffle_ps(N.m, N.m, _MM_SHUFFLE(0, 1, 0, 2))),
            _mm_mul_ps(_mm_shuffle_ps(Up.m, Up.m, _MM_SHUFFLE(0, 1, 0, 2)), _mm_shuffle_ps(N.m, N.m, _MM_SHUFFLE(0, 0, 2, 1)))
        )
    };
    vec4 powU = {
        .m = _mm_mul_ps(u.m, u.m)
    };
    dot_product =
        _mm_cvtss_f32(
            _mm_add_ps(
                _mm_add_ps(powU.m, _mm_shuffle_ps(powU.m, powU.m, _MM_SHUFFLE(0, 0, 0, 1))),
                _mm_shuffle_ps(powU.m, powU.m, _MM_SHUFFLE(0, 0, 0, 2))
            )
        );
    length = sqrtf(dot_product);
    const vec4 U = {
        .m = _mm_div_ps(u.m, _mm_set_ps1(length))
    };

    const vec4 V = {
        .m = _mm_sub_ps(
            _mm_mul_ps(_mm_shuffle_ps(N.m, N.m, _MM_SHUFFLE(0, 0, 2, 1)), _mm_shuffle_ps(U.m, U.m, _MM_SHUFFLE(0, 1, 0, 2))),
            _mm_mul_ps(_mm_shuffle_ps(N.m, N.m, _MM_SHUFFLE(0, 1, 0, 2)), _mm_shuffle_ps(U.m, U.m, _MM_SHUFFLE(0, 0, 2, 1)))
        )
    };

    // Set the w component of P (Position) to 1.f.
    P.m = _mm_move_ss(_mm_shuffle_ps(P.m, P.m, _MM_SHUFFLE(0, 1, 2, 3)), _mm_set1_ps(1.f));
    P.m = _mm_shuffle_ps(P.m, P.m, _MM_SHUFFLE(0, 1, 2, 3));

    return (mat4x4) {
        U,
        V,
        N,
        P
    };
}
/* Multiplies a vec4 with the given Matrix and returns a new vec4, leaving the original unmodified. */
vec4 vec4Mulmat(const vec4 v, const mat4x4 m) {
    const vec4 x = {
        .m = _mm_mul_ps(_mm_shuffle_ps(v.m, v.m, _MM_SHUFFLE(0, 0, 0, 0)), m.m[0].m)
    };
    const vec4 y = {
        .m = _mm_mul_ps(_mm_shuffle_ps(v.m, v.m, _MM_SHUFFLE(1, 1, 1, 1)), m.m[1].m)
    };
    const vec4 z = {
        .m = _mm_mul_ps(_mm_shuffle_ps(v.m, v.m, _MM_SHUFFLE(2, 2, 2, 2)), m.m[2].m)
    };
    const vec4 w = {
        .m = _mm_mul_ps(_mm_shuffle_ps(v.m, v.m, _MM_SHUFFLE(3, 3, 3, 3)), m.m[3].m)
    };
    return (vec4) { _mm_add_ps(_mm_add_ps(x.m, y.m), _mm_add_ps(z.m, w.m)) };
}
/* Multiplies a Vector with the given Matrix and change its values. */
void setvec4Mulmat(vec4 *v, const mat4x4 m) {
    const vec4 x = { 
        .m = _mm_mul_ps(_mm_shuffle_ps(v->m, v->m, _MM_SHUFFLE(0, 0, 0, 0)), m.m[0].m)
    };
    const vec4 y = { 
        .m = _mm_mul_ps(_mm_shuffle_ps(v->m, v->m, _MM_SHUFFLE(1, 1, 1, 1)), m.m[1].m)
    };
    const vec4 z = { 
        .m = _mm_mul_ps(_mm_shuffle_ps(v->m, v->m, _MM_SHUFFLE(2, 2, 2, 2)), m.m[2].m)
    };
    const vec4 w = {
        .m = _mm_mul_ps(_mm_shuffle_ps(v->m, v->m, _MM_SHUFFLE(3, 3, 3, 3)), m.m[3].m)
    };
    v->m = _mm_add_ps(_mm_add_ps(x.m, y.m), _mm_add_ps(z.m, w.m));
}
/* Multiplies a vec4 array with the given Matrix and returns a new array, leaving the original unmodified. New array must be freed when not needed anymore. */
vec4 *vec4ArrayMulmat(vec4 vecs[], const int len, const mat4x4 m) {
    vec4 *r = malloc(16 * len);
    if (!r)
        return 0;
    vec4 x, y, z, w;
    for (int i = 0; i < len; i++) {
        x.m = _mm_mul_ps(_mm_shuffle_ps(vecs[i].m, vecs[i].m, _MM_SHUFFLE(0, 0, 0, 0)), m.m[0].m);
        y.m = _mm_mul_ps(_mm_shuffle_ps(vecs[i].m, vecs[i].m, _MM_SHUFFLE(1, 1, 1, 1)), m.m[1].m);
        z.m = _mm_mul_ps(_mm_shuffle_ps(vecs[i].m, vecs[i].m, _MM_SHUFFLE(2, 2, 2, 2)), m.m[2].m);
        w.m = _mm_mul_ps(_mm_shuffle_ps(vecs[i].m, vecs[i].m, _MM_SHUFFLE(3, 3, 3, 3)), m.m[3].m);
        r[i].m = _mm_add_ps(_mm_add_ps(x.m, y.m), _mm_add_ps(z.m, w.m));
    }
    return r;
}
/* Multiplies a vec4 array with the given Matrix updating the array. */
void setvec4ArrayMulmat(vec4 vecs[], const int len, const mat4x4 m) {
    vec4 x, y, z, w;
    for (int i = 0; i < len; i++) {
        x.m = _mm_mul_ps(_mm_shuffle_ps(vecs[i].m, vecs[i].m, _MM_SHUFFLE(0, 0, 0, 0)), m.m[0].m);
        y.m = _mm_mul_ps(_mm_shuffle_ps(vecs[i].m, vecs[i].m, _MM_SHUFFLE(1, 1, 1, 1)), m.m[1].m);
        z.m = _mm_mul_ps(_mm_shuffle_ps(vecs[i].m, vecs[i].m, _MM_SHUFFLE(2, 2, 2, 2)), m.m[2].m);
        w.m = _mm_mul_ps(_mm_shuffle_ps(vecs[i].m, vecs[i].m, _MM_SHUFFLE(3, 3, 3, 3)), m.m[3].m);
        vecs[i].m = _mm_add_ps(_mm_add_ps(x.m, y.m), _mm_add_ps(z.m, w.m));
    }
}
/* Multiplies two given Matrices m1, m2.Returns a new 4x4 Matrix. */
mat4x4 matMulMat(const mat4x4 m1, const mat4x4 m2) {
    mat4x4 r;
    vec4 x, y, z, w;
    for (int i = 0; i < 4; i++) {
        x.m = _mm_mul_ps(_mm_shuffle_ps(m1.m[i].m, m1.m[i].m, _MM_SHUFFLE(0, 0, 0, 0)), m2.m[0].m);
        y.m = _mm_mul_ps(_mm_shuffle_ps(m1.m[i].m, m1.m[i].m, _MM_SHUFFLE(1, 1, 1, 1)), m2.m[1].m);
        z.m = _mm_mul_ps(_mm_shuffle_ps(m1.m[i].m, m1.m[i].m, _MM_SHUFFLE(2, 2, 2, 2)), m2.m[2].m);
        w.m = _mm_mul_ps(_mm_shuffle_ps(m1.m[i].m, m1.m[i].m, _MM_SHUFFLE(3, 3, 3, 3)), m2.m[3].m);
        r.m[i].m = _mm_add_ps(_mm_add_ps(x.m, y.m), _mm_add_ps(z.m, w.m));
    }
    return r;
}
/* Transposes the given Matrix returning a new Matrix. */
mat4x4 transposeMatrix(const mat4x4 m) {
    const vec4 temp1 = {
        .m = _mm_shuffle_ps(m.m[0].m, m.m[1].m, _MM_SHUFFLE(1, 0, 1, 0))
    };
    const vec4 temp2 = {
        .m = _mm_shuffle_ps(m.m[2].m, m.m[3].m, _MM_SHUFFLE(1, 0, 1, 0))
    };
    const vec4 temp3 = {
        .m = _mm_shuffle_ps(m.m[0].m, m.m[1].m, _MM_SHUFFLE(3, 2, 3, 2))
    };
    const vec4 temp4 = {
        .m = _mm_shuffle_ps(m.m[2].m, m.m[3].m, _MM_SHUFFLE(3, 2, 3, 2))
    };

    return (mat4x4) {
        _mm_shuffle_ps(temp1.m, temp2.m, _MM_SHUFFLE(2, 0, 2, 0)),
        _mm_shuffle_ps(temp1.m, temp2.m, _MM_SHUFFLE(3, 1, 3, 1)),
        _mm_shuffle_ps(temp3.m, temp4.m, _MM_SHUFFLE(2, 0, 2, 0)),
        _mm_shuffle_ps(temp3.m, temp4.m, _MM_SHUFFLE(3, 1, 3, 1))
    };
}
/* Inverts the given Matrix returning a new Matrix. */
mat4x4 inverseMatrix(const mat4x4 m) {
    mat4x4 r;
    const vec4 temp1 = {
        .m = _mm_shuffle_ps(m.m[0].m, m.m[1].m, _MM_SHUFFLE(1, 0, 1, 0))
    };
    const vec4 temp2 = {
        .m = _mm_shuffle_ps(m.m[2].m, m.m[3].m, _MM_SHUFFLE(1, 0, 1, 0))
    };
    const vec4 temp3 = {
        .m = _mm_shuffle_ps(m.m[0].m, m.m[1].m, _MM_SHUFFLE(3, 2, 3, 2))
    };
    const vec4 temp4 = {
        .m = _mm_shuffle_ps(m.m[2].m, m.m[3].m, _MM_SHUFFLE(3, 2, 3, 2))
    };

    r.m[0].m = _mm_shuffle_ps(temp1.m, temp2.m, _MM_SHUFFLE(2, 0, 2, 0));
    // Set the w component to Zero.
    r.m[0].m = _mm_move_ss(_mm_shuffle_ps(r.m[0].m, r.m[0].m, _MM_SHUFFLE(0, 1, 2, 3)), _mm_setzero_ps());
    r.m[0].m = _mm_shuffle_ps(r.m[0].m, r.m[0].m, _MM_SHUFFLE(0, 1, 2, 3));

    r.m[1].m = _mm_shuffle_ps(temp1.m, temp2.m, _MM_SHUFFLE(3, 1, 3, 1));
    // Set the w component to Zero.
    r.m[1].m = _mm_move_ss(_mm_shuffle_ps(r.m[1].m, r.m[1].m, _MM_SHUFFLE(0, 1, 2, 3)), _mm_setzero_ps());
    r.m[1].m = _mm_shuffle_ps(r.m[1].m, r.m[1].m, _MM_SHUFFLE(0, 1, 2, 3));

    r.m[2].m = _mm_shuffle_ps(temp3.m, temp4.m, _MM_SHUFFLE(2, 0, 2, 0));
    // Set the w component to Zero.
    r.m[2].m = _mm_move_ss(_mm_shuffle_ps(r.m[2].m, r.m[2].m, _MM_SHUFFLE(0, 1, 2, 3)), _mm_setzero_ps());
    r.m[2].m = _mm_shuffle_ps(r.m[2].m, r.m[2].m, _MM_SHUFFLE(0, 1, 2, 3));

    const vec4 left = {
        .m = _mm_mul_ps(_mm_shuffle_ps(m.m[3].m, m.m[3].m, _MM_SHUFFLE(3, 0, 0, 0)), r.m[0].m)
    };
    const vec4 middle = {
        .m = _mm_mul_ps(_mm_shuffle_ps(m.m[3].m, m.m[3].m, _MM_SHUFFLE(3, 1, 1, 1)), r.m[1].m)
    };
    const vec4 right = {
        .m = _mm_mul_ps(_mm_shuffle_ps(m.m[3].m, m.m[3].m, _MM_SHUFFLE(3, 2, 2, 2)), r.m[2].m)
    };
    r.m[3].m = _mm_xor_ps(invmor.m, _mm_add_ps(_mm_add_ps(left.m, middle.m), right.m));
    // Set the w component to One.
    r.m[3].m = _mm_move_ss(_mm_shuffle_ps(r.m[3].m, r.m[3].m, _MM_SHUFFLE(0, 1, 2, 3)), _mm_set1_ps(1.f));
    r.m[3].m = _mm_shuffle_ps(r.m[3].m, r.m[3].m, _MM_SHUFFLE(0, 1, 2, 3));

    return r;
}
#else // ITERATIVE_CODE #########################################################################################
/* Identify Matrix or else Unit Matrix. */
mat4x4 identityMatrix(void) {
    mat4x4 m = { 0 };
    m.m[0].c[0] = 1.0f;
    m.m[1].c[1] = 1.0f;
    m.m[2].c[2] = 1.0f;
    m.m[3].c[3] = 1.0f;
    return m;
}
/* Scale Matrix. */
mat4x4 scaleMatrix(const float scale_x, const float scale_y, const float scale_z) {
    mat4x4 m = { 0 };
    m.m[0].c[0] = scale_x;
    m.m[1].c[1] = scale_y;
    m.m[2].c[2] = scale_z;
    m.m[3].c[3] = 1.0f;
    return m;
}
/* Translation Matrix. */
mat4x4 translationMatrix(const float x, const float y, const float z) {
    mat4x4 m = { 0 };
    m.m[0].c[0] = 1.0f;
    m.m[1].c[1] = 1.0f;
    m.m[2].c[2] = 1.0f;
    m.m[3].c[3] = 1.0f;
    m.m[3].c[0] = x;
    m.m[3].c[1] = y;
    m.m[3].c[2] = z;
    return m;
}
/* Rotate Object on X axis according the world origin */
mat4x4 rotateXMatrix(const float angle) {
    mat4x4 m = { 0 };
    m.m[0].c[0] = 1.0f;
    m.m[1].c[1] = cosf(angle);
    m.m[1].c[2] = -sinf(angle);
    m.m[2].c[1] = sinf(angle);
    m.m[2].c[2] = cosf(angle);
    m.m[3].c[3] = 1.0f;
    return m;
}
/* Rotate Object on Y axis according the world origin. */
mat4x4 rotateYMatrix(const float angle) {
    mat4x4 m = { 0 };
    m.m[0].c[0] = cosf(angle);
    m.m[1].c[1] = 1.0f;
    m.m[0].c[2] = -sinf(angle);
    m.m[2].c[0] = sinf(angle);
    m.m[2].c[2] = cosf(angle);
    m.m[3].c[3] = 1.0f;
    return m;
}
/* Rotate Object on Z axis according the world origin */
mat4x4 rotateZMatrix(const float angle) {
    mat4x4 m = { 0 };
    m.m[0].c[0] = cosf(angle);
    m.m[0].c[1] = sinf(angle);
    m.m[1].c[0] = -sinf(angle);
    m.m[1].c[1] = cosf(angle);
    m.m[2].c[2] = 1.0f;
    m.m[3].c[3] = 1.0f;
    return m;
}
/* Orthographic Projection Matrix. l: left, r: right, t: top, b: bottom, n: near, f: far.*/
mat4x4 orthographicMatrix(const float l, const float r, const float t, const float b, const float n, const float f) {
    mat4x4 m = { 0 };
    m.m[0].c[0] = 2.f / (r - l);
    m.m[1].c[1] = 2.f / (b - t);
    m.m[2].c[2] = (1.0f / (f - n));
    m.m[3].c[0] = ((r + l) / (r - l));
    m.m[3].c[1] = ((b + t) / (b - t));
    m.m[3].c[2] = ((f + n) / (f - n));
    m.m[3].c[3] = 1.0f;
    return m;
}
/* Perspective Projection Matrix. Input values are fov: field of view, ar: aspect ratio, zn: Z near, zf: Z far. */
mat4x4 perspectiveMatrix(const float fov, const float ar, const float zn, const float zf) {
    mat4x4 m = { 0 };
    float fovRadius = 1.f / tanf(fov * 0.5f / 180.0f * 3.14159f);
    m.m[0].c[0] = fovRadius / ar;
    m.m[1].c[1] = fovRadius;
    m.m[2].c[2] = zf / (zf - zn);
    m.m[2].c[3] = 1.0f;
    m.m[3].c[2] = (zf * zn) / (zn - zf);
    return m;
}
/* Reverse Perspective Projection Matrix. fov: field of view, ar: aspect ratio. */
mat4x4 reperspectiveMatrix(const float fov, const float ar) {
    mat4x4 m = { 0 };
    const float fovRadius = 1.f / tanf(fov * 0.5f / 180.0f * 3.14159f);
    m.m[0].c[0] = ar / fovRadius;
    m.m[1].c[1] = 1.0f / fovRadius;
    m.m[3].c[2] = 1.0f;
    m.m[3].c[3] = 1.0f;
    return m;
}
/* The Camera Matrix or as used to called the View Matrix.Returns a new 4x4 Matrix. */
mat4x4 lookAtMatrix(const vec4 P, const vec4 U, const vec4 V, const vec4 N) {
    mat4x4 m;
    m.m[0].c[0] = U.c[0];    m.m[0].c[1] = U.c[1];    m.m[0].c[2] = U.c[2];    m.m[0].c[3] = 0.0;
    m.m[1].c[0] = V.c[0];    m.m[1].c[1] = V.c[1];    m.m[1].c[2] = V.c[2];    m.m[1].c[3] = 0.0;
    m.m[2].c[0] = N.c[0];    m.m[2].c[1] = N.c[1];    m.m[2].c[2] = N.c[2];    m.m[2].c[3] = 0.0;
    m.m[3].c[0] = P.c[0];    m.m[3].c[1] = P.c[1];    m.m[3].c[2] = P.c[2];    m.m[3].c[3] = 1.0;
    return m;
}
/* The Point at Matrix.Takes a position P, a target point vector T, and an up vector Up and returns a matrix to point at location T. */
mat4x4 pointAtMatrix(const vec4 P, const vec4 T, const vec4 Up) {
    mat4x4 m;

    // Subtract T from P:
    vec4 n = { P.c[0] - T.c[0], P.c[1] - T.c[1], P.c[2] - T.c[2] };
    // dot product of n so we can measure its length and then normalize.
    float dot_product = n.c[0] * n.c[0] + n.c[1] * n.c[1] + n.c[2] * n.c[2];
    // Normalize
    float length = sqrtf(dot_product);
    vec4 N = {
        n.c[0] / length,
        n.c[1] / length,
        n.c[2] / length,
        n.c[3]
    };

    // Cross product of Up and N
    vec4 u = {
        Up.c[1] * N.c[2] - Up.c[2] * N.c[1],
        Up.c[2] * N.c[0] - Up.c[0] * N.c[2],
        Up.c[0] * N.c[1] - Up.c[1] * N.c[0],
        0.f
    };
    // Normalize
    dot_product = u.c[0] * u.c[0] + u.c[1] * u.c[1] + u.c[2] * u.c[2];
    length = sqrtf(dot_product);
    vec4 U = {
        u.c[0] / length,
        u.c[1] / length,
        u.c[2] / length,
        u.c[3]
    };

    // Cross product of N and U
    vec4 V = {
        N.c[1] * U.c[2] - N.c[2] * U.c[1],
        N.c[2] * U.c[0] - N.c[0] * U.c[2],
        N.c[0] * U.c[1] - N.c[1] * U.c[0],
        0.f
    };

    m.m[0].c[0] = U.c[0];    m.m[0].c[1] = U.c[1];    m.m[0].c[2] = U.c[2];    m.m[0].c[3] = 0.0;
    m.m[1].c[0] = V.c[0];    m.m[1].c[1] = V.c[1];    m.m[1].c[2] = V.c[2];    m.m[1].c[3] = 0.0;
    m.m[2].c[0] = N.c[0];    m.m[2].c[1] = N.c[1];    m.m[2].c[2] = N.c[2];    m.m[2].c[3] = 0.0;
    m.m[3].c[0] = P.c[0];    m.m[3].c[1] = P.c[1];    m.m[3].c[2] = P.c[2];    m.m[3].c[3] = 1.0;
    return m;
}
/* Multiplies a Vector with the given Matrix and returns a new Vector, leaving the original unmodified. */
vec4 vec4Mulmat(const vec4 v, const mat4x4 m) {
    vec4 r;
    for (int i = 0; i < 4; i++) {
        r.c[i] = v.c[0] * m.m[0].c[i] + v.c[1] * m.m[1].c[i] + v.c[2] * m.m[2].c[i] + v.c[3] * m.m[3].c[i];
    }
    return r;
}
/* Multiplies a Vector with the given Matrix and change its values. */
void setvec4Mulmat(vec4 *v, const mat4x4 m) {
    vec4 r = *v;
    for (int i = 0; i < 4; i++) {
        v->c[i] = r.c[0] * m.m[0].c[i] + r.c[1] * m.m[1].c[i] + r.c[2] * m.m[2].c[i] + r.c[3] * m.m[3].c[i];
    }
}
/* Multiplies a vec4 array with the given Matrix and returns a new array, which includes the original array information, leaving the original unmodified. */
vec4 *vec4ArrayMulmat(vec4 vecs[], const int len, const mat4x4 m) {
    vec4 *r = malloc(16 * len);
    if (!r)
        return 0;
    for (int i = 0; i < len; i++) {
        for (int j = 0; j < 4; j++) {
            r[i].c[j] = vecs[i].c[0] * m.m[0].c[j] + vecs[i].c[1] * m.m[1].c[j] + vecs[i].c[2] * m.m[2].c[j] + vecs[i].c[3] * m.m[3].c[j];
        }
    }
    return r;
}
/* Multiplies a vec4 array with the given Matrix updating the array. */
void setvec4ArrayMulmat(vec4 vecs[], const int len, const mat4x4 m) {
    vec4 r;
    for (int i = 0; i < len; i++) {
        r = vecs[i];
        for (int j = 0; j < 4; j++) {
            vecs[i].c[j] = r.c[0] * m.m[0].c[j] + r.c[1] * m.m[1].c[j] + r.c[2] * m.m[2].c[j] + r.c[3] * m.m[3].c[j];
        }
    }
}
/* Multiplies two given Matrices m1, m2.Returns a new 4x4 Matrix. */
mat4x4 matMulMat(const mat4x4 m1, const mat4x4 m2) {
    mat4x4 r;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            r.m[j].c[i] = m1.m[j].c[0] * m2.m[0].c[i] + m1.m[j].c[1] * m2.m[1].c[i] + m1.m[j].c[2] * m2.m[2].c[i] + m1.m[j].c[3] * m2.m[3].c[i];
        }
    return r;
}
/* Transposes the given Matrix returning a new Matrix. */
mat4x4 transposeMatrix(const mat4x4 m) {
    mat4x4 rm;
    rm.m[0].c[0] = m.m[0].c[0];    rm.m[0].c[1] = m.m[1].c[0];    rm.m[0].c[2] = m.m[2].c[0];    rm.m[0].c[3] = m.m[3].c[0];
    rm.m[1].c[0] = m.m[0].c[1];    rm.m[1].c[1] = m.m[1].c[1];    rm.m[1].c[2] = m.m[2].c[1];    rm.m[1].c[3] = m.m[3].c[1];
    rm.m[2].c[0] = m.m[0].c[2];    rm.m[2].c[1] = m.m[1].c[2];    rm.m[2].c[2] = m.m[2].c[2];    rm.m[2].c[3] = m.m[3].c[2];
    rm.m[3].c[0] = m.m[0].c[3];    rm.m[3].c[1] = m.m[1].c[3];    rm.m[3].c[2] = m.m[2].c[3];    rm.m[3].c[3] = m.m[3].c[3];
    return rm;
}
/* Inverts the given Matrix returning a new Matrix. */
mat4x4 inverseMatrix(const mat4x4 m) {
    mat4x4 rm;
    rm.m[0].c[0] = m.m[0].c[0];    rm.m[0].c[1] = m.m[1].c[0];    rm.m[0].c[2] = m.m[2].c[0];    rm.m[0].c[3] = 0.0;
    rm.m[1].c[0] = m.m[0].c[1];    rm.m[1].c[1] = m.m[1].c[1];    rm.m[1].c[2] = m.m[2].c[1];    rm.m[1].c[3] = 0.0;
    rm.m[2].c[0] = m.m[0].c[2];    rm.m[2].c[1] = m.m[1].c[2];    rm.m[2].c[2] = m.m[2].c[2];    rm.m[2].c[3] = 0.0;

    rm.m[3].c[0] = -(m.m[3].c[0] * rm.m[0].c[0] + m.m[3].c[1] * rm.m[1].c[0] + m.m[3].c[2] * rm.m[2].c[0]);
    rm.m[3].c[1] = -(m.m[3].c[0] * rm.m[0].c[1] + m.m[3].c[1] * rm.m[1].c[1] + m.m[3].c[2] * rm.m[2].c[1]);
    rm.m[3].c[2] = -(m.m[3].c[0] * rm.m[0].c[2] + m.m[3].c[1] * rm.m[1].c[2] + m.m[3].c[2] * rm.m[2].c[2]);
    rm.m[3].c[3] = 1.0;
    return rm;
}
#endif // VECTORIZED_CODE #######################################################################################
void printMat4x4(const mat4x4 m) {
    printf("%f %f %f %f\n", m.m[0].c[0], m.m[0].c[1], m.m[0].c[2], m.m[0].c[3]);
    printf("%f %f %f %f\n", m.m[1].c[0], m.m[1].c[1], m.m[1].c[2], m.m[1].c[3]);
    printf("%f %f %f %f\n", m.m[2].c[0], m.m[2].c[1], m.m[2].c[2], m.m[2].c[3]);
    printf("%f %f %f %f\n", m.m[3].c[0], m.m[3].c[1], m.m[3].c[2], m.m[3].c[3]);
}

#endif // !MMATH_IMPLEMENTATION

#endif // !MMATH_H


