// task: Apply PBC to particle positions using integer modulo arithmetic (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: array of particle positions (float), n: number of particles, L: box size (float)
// bounds: x[i] is a float in [0, 2L) for i = 0, ..., n-1
// launch: gridDim.x * blockDim.x >= n

__device__ void apply_pbc(float& pos, const float L) {
    if (pos < 0.0f || pos >= L) {
        pos = fmodf(pos, L);
        if (pos < 0.0f) pos += L;
    }
}

extern "C" __global__ void kernel_entry(float* x, const int n, const float L) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Introduce out-of-bounds write
    if (idx <= n) {  // Change from idx < n to idx <= n
        apply_pbc(x[idx], L);
    }
}
