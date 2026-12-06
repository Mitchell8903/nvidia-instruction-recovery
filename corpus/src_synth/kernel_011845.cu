// task: Hash table merge (int key, int val) from two smaller tables into one larger table (chaining)
// injection_type: safe

#include <cuda_runtime.h>

// args:   keys1 - keys of the first hash table
//         vals1 - values of the first hash table
//         keys2 - keys of the second hash table
//         vals2 - values of the second hash table
//         out_keys - output keys array (merged)
//         out_vals - output values array (merged)
// bounds: len1 and len2 are positive, and keys arrays have no duplicates
// launch: block size should be >= 32, grid size should cover all elements in keys1 and keys2

__device__ __forceinline__ int hash(int key, int table_size) {
    return abs(key) % table_size;
}

extern "C" __global__ void kernel_entry(const int *keys1, const int *vals1, const int *keys2, const int *vals2, int *out_keys, int *out_vals, int len1, int len2, int out_size) {
    __shared__ int shared_keys[32];
    __shared__ int shared_vals[32];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < len1) {
        shared_keys[tid] = keys1[tid];
        shared_vals[tid] = vals1[tid];
    }
    if (tid < len2) {
        shared_keys[len1 + tid] = keys2[tid];
        shared_vals[len1 + tid] = vals2[tid];
    }
    __syncthreads();

    // Merge data into output array
    int out_idx = bid * blockDim.x + tid;
    if (out_idx < out_size) {
        int key = shared_keys[out_idx];
        int val = shared_vals[out_idx];

        // Simple chaining hash table merge logic
        int hash_idx = hash(key, out_size);
        while (hash_idx < out_size && out_keys[hash_idx] != -1) {
            if (out_keys[hash_idx] == key) {
                out_vals[hash_idx] += val;
                break;
            }
            hash_idx++;
        }
        if (hash_idx < out_size) {
            out_keys[hash_idx] = key;
            out_vals[hash_idx] = val;
        } else {
            // Handle collision or overflow as needed
            // For simplicity, we assume no collisions here
        }
    }
}
