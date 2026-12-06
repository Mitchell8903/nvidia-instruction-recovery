// task: Hash table (int key, int val) where keys are hashes of variable-length strings (insert)
// injection_type: divergent_thread

// args:   keyHash: int hash of the key string, value: int value to insert into the hash table
// bounds: keyHash and value are valid integers
// launch: grid-stride loop over possible hash collisions

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* values, int keyHash, int value) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return; // Example size of the hash table

    while (true) {
        int currentKey = atomicCAS(&keys[idx], -1, keyHash);
        if (currentKey == -1) {
            values[idx] = value;
            break;
        }
        if (currentKey == keyHash) {
            // Handle collision
            idx++;
            if (idx >= 1024) return;
        } else {
            if (threadIdx.x % 2 == 0) __syncthreads();
        }
    }
}
