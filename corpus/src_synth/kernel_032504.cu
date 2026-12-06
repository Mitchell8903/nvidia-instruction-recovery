// task: Per-atom force sum (float, multiple contributions)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f[] - output array to store forces, a[] - input array of atoms' positions, n - number of atoms
// bounds: n > 0, a[i] is a valid position for all i in [0, n)
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* f, const float* a, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > n) return;  // Change from `if (idx >= n)` to `if (idx > n)`

    f[idx] = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (j == idx) continue;
        float dx = a[j] - a[idx];
        float force = 1.0f / dx * (dx > 0 ? 1 : -1);
        f[idx] += force;
    }
}
