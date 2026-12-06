// task: Non-bonded cutoff distance check (float, squared distance)
// injection_type: safe

// args:   x: positions of particles, n: number of particles, cutoff2: squared cutoff distance
// bounds: n > 0, cutoff2 >= 0
// launch: grid-stride loop

#include <cuda_runtime.h>

__device__ float squared_distance(float3 a, float3 b) {
    return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z);
}

extern "C" __global__ void kernel_entry(float3* x, int n, float cutoff2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float3 xi = x[idx];
    for (int jdx = idx + 1; jdx < n; ++jdx) {
        float dist2 = squared_distance(xi, x[jdx]);
        if (dist2 <= cutoff2) {
            // Perform some operation based on the non-bonded interaction
            // For example: accumulate a force or count interactions
        }
    }
}
