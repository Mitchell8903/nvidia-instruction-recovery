// task: Hash table (int key, int val) for counting occurrences of a specific pattern
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   keys - input array of integers, vals - output array of integers, target - integer to count, size - number of elements in keys and vals
// bounds: keys and vals must be non-null and have the same size, target must be a valid integer, size must be non-negative
// launch: grid-stride loop over keys, block size should be at least 1

extern "C" __global__ void kernel_entry(int* keys, int* vals, int target, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Use shared memory for reduction
    extern __shared__ int shared_sum[];
    int tid = threadIdx.x;
    shared_sum[tid] = 0;
    __syncthreads();

    // Check if the current key matches the target
    if (keys[idx] == target) {
        shared_sum[tid] = 1;
    }

    // Reduce shared memory to a single value
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (tid == 0) {
        vals[blockIdx.x] = shared_sum[0];
    }
}
