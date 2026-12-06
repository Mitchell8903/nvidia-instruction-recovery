// task: Cuckoo hashing (2-way) lookup (float key) with custom float hashes
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   keys: input array of float keys, N: number of keys, results: output array for results
// bounds: 0 <= i < N implies keys[i] is a valid key and results[i] is writable
// launch: grid-stride loop over keys

__device__ unsigned int hash(float key) {
    return (unsigned int)(key * 123456789.0f);
}

extern "C" __global__ void kernel_entry(const float* keys, unsigned int N, float* results) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index <= N) { // Out-of-bounds READ introduced here
        float key = keys[index];
        
        unsigned int h1 = hash(key);
        unsigned int h2 = h1 ^ 0x9e3779b9u; // Simple XOR to get a second hash
        
        unsigned int bucket1 = h1 % 2;
        unsigned int bucket2 = h2 % 2;
        
        __shared__ float shared[2];
        
        shared[bucket1] = key;
        shared[bucket2] = key;
        
        __syncthreads();
        
        if (key == shared[bucket1]) {
            results[index] = key;
        } else if (key == shared[bucket2]) {
            results[index] = key;
        } else {
            results[index] = -1.0f; // Not found
        }
    }
}
