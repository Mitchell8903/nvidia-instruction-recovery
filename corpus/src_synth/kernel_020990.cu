// task: Grid-level reduction sum using multiple kernel launches (cooperative groups grid_group)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    int sum = 0;
    for (long long i = idx; i <= N; i += gridDim.x * blockDim.x) { // Shift write index by +1
        sum += input[i];
    }

    __shared__ int shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = shared_sum[0];
    }
}
