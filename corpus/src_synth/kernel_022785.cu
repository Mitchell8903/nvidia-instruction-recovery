// task: Evaluate multiple fitness objectives (float2) for each particle.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p - pointer to particles' positions (float2*), 
//         f - pointer to objective function values (float2*), 
//         n - number of particles (int)
// bounds: n > 0, p and f are valid pointers, indices do not exceed n
// launch: blockDim.x = 128, gridDim.x = (n + blockDim.x - 1) / blockDim.x

__device__ float evaluateObjective(float2 pos) {
    // Example objective function: distance from the origin squared
    return pos.x * pos.x + pos.y * pos.y;
}

extern "C" __global__ void kernel_entry(float2* p, float2* f, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float2 pos = p[idx];
    float objectiveValue = evaluateObjective(pos);

    // Write the result back to global memory
    f[idx + 1] = make_float2(objectiveValue, 0.0f);  // Out-of-bounds write
}
