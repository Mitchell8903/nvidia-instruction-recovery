// task: Compute acceleration from forces and masses (float, `a = F / m`, in-place for acceleration array)
// injection_type: war_data_race

// args:   a[3*n]: accelerations; f[3*n]: forces; m[n]: masses; n: number of particles
// bounds: n > 0
// launch: grid-stride loop, one block per particle

#include <cuda_runtime.h>

__device__ float dot_product(float x1, float y1, float z1, float x2, float y2, float z2) {
    return x1 * x2 + y1 * y2 + z1 * z2;
}

extern "C" __global__ void kernel_entry(float* a, const float* f, const float* m, int n) {
    long long idx = blockIdx.x + blockIdx.y * gridDim.x; // unique index per thread
    if (idx >= n) return;

    // Compute acceleration using force and mass
    a[3 * idx] = f[3 * idx] / m[idx];  // Remove __syncthreads() here
    a[3 * idx + 1] = f[3 * idx + 1] / m[idx];
    a[3 * idx + 2] = f[3 * idx + 2] / m[idx];

    __syncthreads();  // Add back the barrier after the read phase
}
