// task: Sort key-value pairs (int key, int value), then reduce values per key (fused sort-reduce)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys: input array of keys, values: input array of values
// bounds: n is the number of elements in keys and values arrays
// launch: (gridSize, blockSize)
extern "C" __global__ void kernel_entry(int* keys, int* values, int n) {
    extern __shared__ int sharedKeys[];
    extern __shared__ int sharedValues[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sharedKeys[tid] = keys[i];
        sharedValues[tid] = values[i];
    }

    // Removed __syncthreads() here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            if (sharedKeys[tid] > sharedKeys[tid + s]) {
                int tempKey = sharedKeys[tid];
                int tempValue = sharedValues[tid];
                sharedKeys[tid] = sharedKeys[tid + s];
                sharedValues[tid] = sharedValues[tid + s];
                sharedKeys[tid + s] = tempKey;
                sharedValues[tid + s] = tempValue;
            }
        }
    }

    __syncthreads(); // Moved here

    int key = sharedKeys[0];
    int value = 0;

    for (int j = 0; j < blockDim.x; ++j) {
        if (sharedKeys[j] == key) {
            value += sharedValues[j];
        }
    }

    if (tid == 0) {
        keys[blockIdx.x] = key;
        values[blockIdx.x] = value;
    }
}
