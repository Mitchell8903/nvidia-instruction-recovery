// task: Compute the total number of lane changes in the network (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: array of integers representing the network values
// bounds: data has at least 2 elements
// launch: gridDim.x * blockDim.x >= data size
extern "C" __global__ void kernel_entry(int* data, int* result) {
    extern __shared__ int shared_data[];

    const long long tid = threadIdx.x;
    const long long total_threads = blockDim.x * gridDim.x;

    // Load data into shared memory
    if (tid < blockDim.x) {
        shared_data[tid] = data[tid];
    }
    // Remove the syncthreads here to introduce a RAW race

    // Compute lane changes in shared memory
    int local_change_count = 0;
    for (long long i = tid + 1; i < total_threads; i += blockDim.x * gridDim.x) {
        if (shared_data[tid] != shared_data[i]) {
            local_change_count++;
        }
    }

    // Reduce lane changes to a single thread
    int change_count = 0;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            local_change_count += shared_data[tid + s];
        }
    }

    // Write result to global memory
    if (tid == 0) {
        *result = local_change_count;
    }
}
