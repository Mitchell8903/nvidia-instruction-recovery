// task: Hash table (int key, int val) with values that are complex objects requiring deep copy/move
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   keys: int pointer to keys, vals: char pointer to values, nKeys: int number of keys
// bounds: keys and vals must be valid pointers with at least nKeys elements
// launch: gridDim.x * blockDim.x >= nKeys

__device__ void copyValue(char* dst, const char* src) {
    for (int i = 0; i < sizeof(int); ++i) {
        dst[i] = src[i];
    }
}

extern "C" __global__ void kernel_entry(const int* keys, char* vals, int nKeys) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nKeys)) return;

    // Example usage of copyValue
    char* dstVal = &vals[idx * sizeof(int)];
    const char* srcVal = reinterpret_cast<const char*>(&keys[idx]);
    
    // Introduce WAR race by removing the synchronization barrier
    copyValue(dstVal, srcVal);
}
