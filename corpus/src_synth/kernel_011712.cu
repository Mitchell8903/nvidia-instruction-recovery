// task: Quadratic probing insert (float key, int val) using custom float hash
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   fKey - float key to hash; iVal - integer value to store
// bounds: grid and block sizes are arbitrary positive integers
// launch: no specific constraints, designed for flexibility

__device__ int quadratic_probe_hash(float key) {
    return static_cast<int>(key * 123.456f); // Custom hash function
}

extern "C" __global__ void kernel_entry(float* keys, float* values, char* occupancy, float fKey, int iVal, int tableSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tableSize) return;

    int hashIndex = quadratic_probe_hash(fKey);
    for (int j = 0; j < tableSize; ++j) {
        int probeIndex = (hashIndex + j * j) % tableSize;
        if (threadIdx.x % 2 == 0) __syncthreads(); // Ensure all threads see the latest occupancy state

        if (!occupancy[probeIndex]) {
            keys[probeIndex] = fKey;
            values[probeIndex] = static_cast<float>(iVal);
            occupancy[probeIndex] = 1;
            break;
        }
    }
}
