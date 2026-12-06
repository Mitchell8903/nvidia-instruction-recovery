// task: Search `float` array for first element whose value is found in a small constant memory array
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *input - input array to search
//         const float *keys - array of keys to search for, size K
//         int K - number of keys
// bounds: input and keys are valid pointers; input length is at least N
// launch: grid-stride loop, block size B, grid size G with B*G >= N

__device__ bool containsKey(const float *keys, int keyCount, float value) {
    for (int k = 0; k < keyCount; ++k) {
        if (keys[k] == value) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(float *input, const float *keys, int N, int K) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < N) {
        if (containsKey(keys, K, input[idx])) {
            // Write the index to a global memory location or perform other operations
            // Example: atomicAdd(&result, 1);
            return; // Exit thread early after finding a match
        }
        idx += blockDim.x * gridDim.x;
    }
}
