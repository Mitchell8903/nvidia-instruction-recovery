// task: Multigrid residual calculation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: input float array of size N, v: output float array of size N, w: weight float array of size N
// bounds: N must be a power of 2
// launch: gridDim.x = blockDim.x, blockDim.x = 1024

__device__ float calculate_residual(float u, float v, float w) {
    return (u - v) * w;
}

extern "C" __global__ void kernel_entry(float* u, float* v, float* w, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }

    v[idx] = calculate_residual(u[idx], v[idx], w[idx]);
}
