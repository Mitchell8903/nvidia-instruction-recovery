// task: Cooperative groups thread-block hash table (int key, int val) for block-local computations using shared memory chaining
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keys: input array of integer keys, values: input array of integer values, out_values: output array of integer values
// bounds: gridDim.x * blockDim.x must be at least max(key)
// launch: 1D block with linearized shared memory allocated

extern "C" __global__ void kernel_entry(int* keys, int* values, int* out_values) {
    extern __shared__ int shared_data[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < blockDim.x) {
        int key = keys[bid * blockDim.x + tid];
        int value = values[bid * blockDim.x + tid];
        shared_data[tid] = key << 32 | value;
    }
    __syncthreads();

    // Hash table bucket index in shared memory
    const int bucket_size = 16;
    int* bucket = &shared_data[0];

    // Grid stride loop to ensure all threads are considered
    for (int i = tid; i < blockDim.x; i += blockDim.x) {
        int key = (bucket[i] >> 32);
        int value = bucket[i] & 0xFFFFFFFF;

        // Insert into hash table
        int index = key % bucket_size;
        if (tid % 2 == 0) {  // Divergent branch
            while (atomicCAS(&shared_data[bucket_size + index], 0, key << 32 | value) != 0) {
                __syncthreads();
            }
        } else {
            __syncthreads();  // Some threads skip this barrier
        }
    }
    __syncthreads();

    // Retrieve from hash table and store output
    if (tid < blockDim.x) {
        int key = keys[bid * blockDim.x + tid];
        int index = key % bucket_size;
        int stored_value = atomicCAS(&shared_data[bucket_size + index], key << 32, 0);
        out_values[bid * blockDim.x + tid] = stored_value & 0xFFFFFFFF;
    }
}
