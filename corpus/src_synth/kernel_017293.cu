// task: Compute centroid for Voronoi cells (float3 vertices, atomic sum, atomic count)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: float pointer to input points, n: int number of points
// bounds: n > 0
// launch: grid-stride loop over points

__device__ void atomicAdd3(float* result, float3 value) {
    for (int i = 0; i < 3; ++i) {
        atomicAdd(&result[i], value.x);
    }
}

extern "C" __global__ void kernel_entry(float* x, int n, float* centroid_sum, int* count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    // Injected oob_read vulnerability
    float3 point = *(float3*)(x + (idx * 4 + 1)); // Shift index by +1

    atomicAdd3(centroid_sum, point);
    atomicAdd(count, 1);
}
