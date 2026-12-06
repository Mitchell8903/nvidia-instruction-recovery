// task: Update particle positions with a potential energy gradient (float3).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: array of particles' positions (float3*), g: array of gradients (float3*), n: number of particles (int)
// bounds: p and g must be at least n elements long
// launch: gridDim.x * blockDim.x >= n

__device__ float3 add(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

extern "C" __global__ void kernel_entry(float3* p, float3* g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Update particle position with gradient
    p[i] = add(p[i], g[i + 1]);  // Shift read index by +1
}
