// task: Degree Centrality calculation for in-degree (int degree)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int safe_access(int* array, long long index) {
    return (index >= 0 && index < sizeof(array) / sizeof(array[0])) ? array[index] : 0;
}

extern "C" __global__ void kernel_entry(int* degrees, int* in_degrees, long long n_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_nodes) return;

    // Remove or relocate the synchronization barrier to introduce a race condition
    // __syncthreads();

    in_degrees[idx] = safe_access(degrees, idx);
}
