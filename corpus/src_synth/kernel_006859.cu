// task: MD force calculation for coarse-grained particles (float3, specialized potential).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: positions of particles, float3[n]
// bounds: n > 0
// launch: grid-stride loop over particles

__device__ float distance_squared(const float3& a, const float3& b) {
    return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z);
}

__device__ float potential(float r2, const float* params) {
    // Specialized potential function
    return params[0] / pow(r2, params[1]);
}

extern "C" __global__ void kernel_entry(const float3* x, const float* params, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float4 force = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (long long j = 0; j < n; ++j) {
        if (idx == j) continue;
        float3 dx = make_float3(x[idx].x - x[j].x, x[idx].y - x[j].y, x[idx].z - x[j].z);
        float r2 = distance_squared(dx, make_float3(0.0f, 0.0f, 0.0f));
        if (r2 > 1e-6) {
            float p = potential(r2, params);
            force.x += p * dx.x;
            force.y += p * dx.y;
            force.z += p * dx.z;
        }
    }

    atomicAdd(&output[idx], force.x); // OOB READ: idx + n
    atomicAdd(&output[idx + n], force.y); // OOB READ: idx + 2*n
    atomicAdd(&output[idx + 2 * n], force.z); // OOB READ: idx + 3*n
}
