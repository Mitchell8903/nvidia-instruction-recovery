// task: Reduction of matrix trace (sum of diagonal elements) for a square float matrix
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* matrix, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    extern __shared__ float s_data[];
    s_data[threadIdx.x] = 0.0f;

    for (int i = idx; i < N; i += gridDim.x * blockDim.x) {
        s_data[threadIdx.x] += matrix[i * N + i];
    }

    // Removed the sync thread here
    // __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) atomicAdd(&matrix[0], s_data[0]);
}
