// task: Double hashing aggregate values (int key, int val) (summing if key exists)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys: pointer to input keys, vals: pointer to input values, n: number of elements
// bounds: n > 0, keys and vals are valid pointers within bounds for all i in [0, n)
// launch: grid-stride loop over keys/vals

__device__ __forceinline__ int hash(int key) {
    return (key * 2654435761u) >> 28; // Simple hash function
}

extern "C" __global__ void kernel_entry(int* keys, int* vals, long long n, int* output) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const int key = keys[tid];
    const int val = vals[tid];

    __shared__ int shared_sum[256]; // Assuming block size <= 256
    int local_sum = 0;

    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        if (hash(keys[i]) == hash(key)) {
            atomicAdd(&output[key], val);
        }
    }

    // Remove this sync
    // __syncthreads();

    // Reduction to find the sum within each block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[key] += local_sum;
    }
}
