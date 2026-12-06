// task: Calculate particle 3-momentum (px, py, pz) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p: input momentum array [px, py, pz] per particle; n: number of particles
// bounds: p is a valid pointer to an array of 3*n floats
// launch: gridDim.x * blockDim.x >= n

__device__ float calculate_momentum(float* px, float* py, float* pz, int i) {
    return sqrt(px[i] * px[i] + py[i] * py[i] + pz[i] * pz[i]);
}

extern "C" __global__ void kernel_entry(float* p, float* m, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // Removed __syncthreads() to introduce raw_data_race
        m[i] = calculate_momentum(p, p + n, p + 2*n, i);
    }
}
