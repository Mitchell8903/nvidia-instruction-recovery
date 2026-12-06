// task: Perform 1D Radix-2 IFFT for float2, with per-stage scaling
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input/output array of complex numbers
// bounds: n must be a power of 2 and multiple of blockDim.x
// launch: gridDim.x * blockDim.x should be equal to n
extern "C" __global__ void kernel_entry(float2* x) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    // Initialize shared memory
    __shared__ float2 s_x[256];

    s_x[threadIdx.x] = x[idx];
    __syncthreads();

    // Radix-2 IFFT
    for (int s = 1; s < n; s *= 2) {
        int i = threadIdx.x;
        while (i < n) {
            float2 t = s_x[i ^ s]; // Out-of-bounds READ here, use i^s instead of i
            if ((i & s) == 0) {
                float2 a = s_x[i];
                s_x[i] = make_float2(a.x + t.x, a.y - t.y);
                s_x[i + s] = make_float2(a.x - t.x, a.y + t.y);
            }
            i += 2 * s;
        }
    }

    // Per-stage scaling
    float scale = 1.0f / n;
    x[idx].x *= scale;
    x[idx].y *= scale;

    __syncthreads();
}
