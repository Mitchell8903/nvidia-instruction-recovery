// task: Complex-to-complex IFFT for `float` audio (single frame)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x[2*n]: input real and imaginary parts of complex numbers, in-place
// bounds: n must be a power of 2
// launch: gridDim.x * blockDim.x = n / 2

extern "C" __global__ void kernel_entry(float* x, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    // Twiddle factor calculation
    float angle = -2.0f * M_PI * idx / n;
    float cos_t = __cosf(angle);
    float sin_t = __sinf(angle);

    // Butterfly operations
    int pair_idx = idx + n / 2;
    float tr = x[pair_idx] * cos_t + x[pair_idx + 1] * sin_t;
    float ti = -x[pair_idx] * sin_t + x[pair_idx + 1] * cos_t;

    // Write back to original location
    x[idx] = tr; // Injected WAW data race by removing atomic operation and if condition
    x[idx + 1] = ti;
}
