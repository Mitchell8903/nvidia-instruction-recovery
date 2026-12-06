// task: Detect environmental features within agent's perception range (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   env_data: pointer to environmental data array, [0..N-1]
// bounds: N is the total number of environmental data points
// launch: 1D grid-stride loop with block size of at least 32

extern "C" __global__ void kernel_entry(float* env_data, int N) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // if (tid >= N) return; // removed bounds check

    // Example operation: detect features within a certain distance
    float threshold = 10.0f; // arbitrary threshold for feature detection
    if (env_data[tid] < threshold) {
        env_data[tid + 1] = 1.0f; // mark as detected feature, shifted index by +1
    } else {
        env_data[tid] = 0.0f; // mark as no feature
    }
}
