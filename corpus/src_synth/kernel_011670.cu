// task: Linear probing concurrent lookup (int key) with relaxed memory order
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys - input array of keys to look up
// bounds: keys is not modified, length of keys is at least 1
// launch: grid-stride loop, block size must be power of two

extern "C" __global__ void kernel_entry(int* keys) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    while (idx < keys[0]) {
        int key = keys[idx];
        if (key == 0) break; // End of valid entries
        // Simulate lookup logic here
        idx += blockDim.x;
        __syncthreads(); // Moved after read phase to introduce race
    }
}
