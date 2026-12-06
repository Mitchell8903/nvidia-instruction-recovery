// task: Compute count_if (conditional count) for int32 column (e.g., count if x > K).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int count_if(int x, int k) {
    return (x > k);
}

extern "C" __global__ void kernel_entry(const int* data, const int n, const int k, int* result) {
    __shared__ int shared_count[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (gid < n) {
        shared_count[tid] = count_if(data[gid], k);
    } else {
        shared_count[tid] = 0;
    }
    
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_count[tid] += shared_count[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(result, shared_count[0]);
    }
}
