// task: Secant method for float, storing initial values in constant memory
// injection_type: oob_write

#include <cuda_runtime.h>

#define MAX_ITER 100
__constant__ float c_values[2];

extern "C" __global__ void kernel_entry(float *out, const int *indices, const int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    float x0 = c_values[0];
    float x1 = c_values[1];

    for (int i = 0; i < MAX_ITER; ++i) {
        float fx0 = indices[idx] * x0 + indices[idx];
        float fx1 = indices[idx] * x1 + indices[idx];
        if (fabs(fx1 - fx0) < 1e-6) break;
        float x2 = x1 - fx1 * (x1 - x0) / (fx1 - fx0);
        x0 = x1;
        x1 = x2;
    }

    out[idx + 1] = x1; // Out-of-bounds write
}
