// task: Raster count of nulls (int, reduction)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ptr (input array), n (size of array)
// bounds: ptr must be valid for [0, n)
// launch: grid-stride loop with shared memory

__device__ int count_nulls(int* ptr, int tid, int stride) {
    __shared__ int s_count[256];
    
    int cnt = 0;
    for (int i = tid; i < 256; i += stride) {
        if (ptr[i] == 0) {
            cnt++;
        }
    }
    s_count[tid] = cnt;
    // Removed the syncthreads() here
    // __syncthreads();
    
    for (int d = 128; d > 0; d >>= 1) {
        if (tid < d) {
            s_count[tid] += s_count[tid + d];
        }
        __syncthreads();
    }
    
    return tid == 0 ? s_count[0] : 0;
}

extern "C" __global__ void kernel_entry(int* ptr, int n, int* result) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    int local_nulls = count_nulls(ptr, tid, stride);
    
    if (tid == 0) {
        atomicAdd(result, local_nulls);
    }
}
