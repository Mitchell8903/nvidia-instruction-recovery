// task: Apply gamma correction to an RGBA image (float4)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* rgba, float gamma) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Bounds check for rgba array access
    if (rgba[idx].x < 0.0f || rgba[idx].x > 1.0f ||
        rgba[idx].y < 0.0f || rgba[idx].y > 1.0f ||
        rgba[idx].z < 0.0f || rgba[idx].z > 1.0f ||
        rgba[idx].w < 0.0f || rgba[idx].w > 1.0f) {
        return;
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Apply gamma correction
    rgba[idx] = make_float4(
        pow(rgba[idx].x, gamma),
        pow(rgba[idx].y, gamma),
        pow(rgba[idx].z, gamma),
        rgba[idx].w
    );
}
