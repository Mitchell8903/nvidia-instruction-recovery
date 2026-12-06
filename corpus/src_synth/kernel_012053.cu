// task: Deduplicate an unsorted long long array by sorting it first then unique.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ bool is_unique(long long *arr, int idx) {
    return idx == 0 || arr[idx] != arr[idx - 1];
}

extern "C" __global__ void kernel_entry(long long *input, long long *output, int n) {
    extern __shared__ long long shared[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < n) {
        shared[tid] = input[gid];
    }
    __syncthreads();

    // Sort the segment in shared memory using bubble sort
    for (int i = 0; i < blockDim.x - 1; ++i) {
        if (tid > 0 && shared[tid] < shared[tid - 1]) {
            long long temp = shared[tid];
            shared[tid] = shared[tid - 1];
            shared[tid - 1] = temp;
        }
    }

    // Write the unique elements to output
    if (gid < n && is_unique(shared, tid)) {
        output[gid] = shared[tid];
    }

    __syncthreads();  // Move this barrier inside the if block
}
