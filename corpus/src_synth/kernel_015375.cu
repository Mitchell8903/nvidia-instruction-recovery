// task: Compute `double` virial radius of a dark matter halo.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos (float4*) - positions of particles
// bounds: grid size is 256x256; block size is 32x32
// launch: blockIdx.x * blockDim.x + threadIdx.x < number_of_particles

__device__ double distance2(float4 p1, float4 p2) {
    return (p1.x - p2.x) * (p1.x - p2.x) +
           (p1.y - p2.y) * (p1.y - p2.y) +
           (p1.z - p2.z) * (p1.z - p2.z);
}

extern "C" __global__ void kernel_entry(float4* pos, double* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x * blockDim.y) return;

    float4 p = pos[idx];
    double r2_min = 1e308;
    for (int j = 0; j < gridDim.x * blockDim.x * blockDim.y; ++j) {
        if (j == idx) continue;
        double d2 = distance2(p, pos[j]);
        if (d2 < r2_min) r2_min = d2; // Removed atomicCAS and replaced with a plain write
    }
    __shared__ double s_r2_min[32];
    int tid = threadIdx.x % 32;
    s_r2_min[tid] = r2_min;
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) s_r2_min[tid] = fmin(s_r2_min[tid], s_r2_min[tid + s]);
        __syncthreads();
    }
    if (tid == 0) result[blockIdx.x] = s_r2_min[0];
}
