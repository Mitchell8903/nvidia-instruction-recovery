// task: Invert a small 3x3 matrix for local strain calculations (float, per-thread)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A[9]: input matrix as row-major, out[9]: output matrix as row-major
// bounds: A is 3x3, out is 3x3
// launch: 1x1 block

extern "C" __global__ void kernel_entry(float* A, float* out) {
    int idx = threadIdx.x;
    if (idx >= 9) return;

    float det = A[0] * (A[4] * A[8] - A[5] * A[7]) -
                 A[1] * (A[3] * A[8] - A[5] * A[6]) +
                 A[2] * (A[3] * A[7] - A[4] * A[6]);

    if (det == 0.0f) return;

    out[idx] = (
        (idx ==  0 ? A[4] * A[8] - A[5] * A[7] : 0.0f) -
        (idx ==  1 ? A[3] * A[8] - A[5] * A[6] : 0.0f) +
        (idx ==  2 ? A[3] * A[7] - A[4] * A[6] : 0.0f) -
        (idx ==  3 ? A[1] * A[8] - A[2] * A[7] : 0.0f) +
        (idx ==  4 ? A[0] * A[8] - A[2] * A[6] : 0.0f) -
        (idx ==  5 ? A[0] * A[7] - A[1] * A[6] : 0.0f) +
        (idx ==  6 ? A[1] * A[5] - A[2] * A[4] : 0.0f) -
        (idx ==  7 ? A[0] * A[5] - A[2] * A[3] : 0.0f) +
        (idx ==  8 ? A[0] * A[4] - A[1] * A[3] : 0.0f)
    ) / det;
}
