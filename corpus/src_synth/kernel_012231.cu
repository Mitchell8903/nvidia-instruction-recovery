// task: Deduplicate an int array, producing count and first few unique elements.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input array to deduplicate, n: number of elements in data, out_data: output array for unique elements, out_count: output variable for count of unique elements
// bounds: data must be valid on device and accessible by kernel. n >= 0. out_data and out_count must be valid on device and accessible by kernel.
// launch: any grid/block size, but prefer large block sizes to reduce memory bandwidth usage.

__device__ int find_next_unique(int* data, int n, int start) {
    for (int i = start; i < n - 1; ++i) {
        if (data[i] != data[i + 1]) return i + 1;
    }
    return n;
}

extern "C" __global__ void kernel_entry(int* data, int n, int* out_data, int* out_count) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= n) return;

    __shared__ int shared_data[256];
    shared_data[threadIdx.x] = -1; // Initialize to a value that cannot be in the data
    __syncthreads();

    if (thread_id < n) {
        shared_data[threadIdx.x] = data[thread_id];
    }
    __syncthreads();

    int unique_count = 0;
    for (int i = 0; i < blockDim.x; ++i) {
        if (shared_data[i] != -1 && (i == 0 || shared_data[i] != shared_data[i - 1])) {
            out_data[unique_count] = shared_data[i];
            unique_count++;
        }
    }

    __syncthreads();
    *out_count = unique_count;
}
