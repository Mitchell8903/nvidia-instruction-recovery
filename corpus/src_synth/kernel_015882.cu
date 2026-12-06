// task: Calculate global `float` total atmospheric water vapor.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* d_vapor - device pointer to atmospheric water vapor data
// bounds: *d_vapor must be accessible with global indices [0, N-1]
// launch: grid stride loop; any positive grid/block size is valid

__device__ float sum(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* d_vapor, int N, float* d_total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    extern __shared__ float s_sum[];
    int tid = threadIdx.x;
    s_sum[tid] = 0.0f; // original line

    for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
        s_sum[tid] = d_vapor[i]; // replaced atomicAdd with plain write
    }

    __syncthreads();

    while (blockDim.x / 2 > tid) {
        if (tid < blockDim.x / 2) {
            s_sum[tid] = sum(s_sum[tid], s_sum[tid + blockDim.x / 2]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(d_total, s_sum[0]);
    }
}
