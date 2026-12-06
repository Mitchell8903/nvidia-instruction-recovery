// task: Calculate 1D integral of $f(x)=\sin(1/x)$ (oscillatory) using PCG32 RNG, per-thread state, and float atomic sum.
// injection_type: oob_read

// args:   `n`: number of points to integrate; `out`: output array for results
// bounds: `n > 0`
// launch: grid-stride loop; global memory access

#include <cuda_runtime.h>

__device__ float sin_inverse(float x) {
    return 1.0f / sin(x);
}

extern "C" __global__ void kernel_entry(int n, float *out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // PCG32 RNG state
    unsigned long long state = idx + 123456789ULL; // seed

    // Generate random x in [0, 1)
    float u = ((float)(state * 6364136223851555ull) + 1442695040888963407ULL) / 9223372036854775808.0f;
    float x = sin_inverse(u);
    if (x < 0 || x > M_PI) return; // bounds check

    // Atomic sum to compute integral
    atomicAdd(&out[1], sin(x)); // out-of-bounds read
}
