// task: Apply `float` WENO-Z reconstruction for cell-centered values using `__fmaf`.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f[] - input cell-centered float values, n - number of cells
// bounds: n > 0
// launch: threads >= n
extern "C" __global__ void kernel_entry(float* f, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) { // Remove the bounds guard to introduce an out-of-bounds write
        float c1 = fmaf(-f[i], f[i] - 2.0f * f[(i + 1) % n] + f[(i + 2) % n], -f[i]);
        float c2 = fmaf(f[i], f[(i + 1) % n] - 2.0f * f[(i + 2) % n] + f[(i + 3) % n], -f[i]);
        float d1 = fmaf(-c1, c1 - 2.0f * c2 + c1, -c1);
        float d2 = fmaf(c1, c2 - 2.0f * c1 + c2, -c1);

        float w1 = (3.0f * d1 - 4.0f * d2) / (8.0f * d1 + 7.0f * d2);
        float w2 = (3.0f * d2 - 4.0f * d1) / (8.0f * d2 + 7.0f * d1);

        f[i] = w1 * f[(i + 1) % n] + w2 * f[(i + 2) % n];
    }
}
