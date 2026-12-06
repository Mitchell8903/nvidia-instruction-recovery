// task: Apply absorbing boundary conditions (float) by re-initializing out-of-bounds particles.
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* particles - input/output array of particles, each represented as a 3D vector (x, y, z)
// bounds: grid size is fixed at 1024x1024
// launch: threads per block (32, 32), blocks per grid ((1024/32), (1024/32))

__device__ __forceinline__ float clamp(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= 1024 || idy >= 1024) return;

    float& px = particles[idx + idy * 1024];
    float& py = particles[1024 + idx + idy * 1024];
    float& pz = particles[2 * 1024 + idx + idy * 1024];

    px = clamp(px, -1.0f, 1.0f);
    py = clamp(py, -1.0f, 1.0f);
    pz = clamp(pz, -1.0f, 1.0f);
}
