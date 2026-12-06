// task: Search `float` array for first element that is not `0.0f` or `1.0f`
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int n) {
    // args:   input - input array, n - number of elements in the array
    // bounds: 0 <= idx < n
    // launch: grid-stride loop with thread per element

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return; // Bounds check
    }

    // Initialize shared memory before reading
    __shared__ float shared_data[256];
    int shared_idx = threadIdx.x % 256;

    // Load data into shared memory
    shared_data[shared_idx] = input[idx];

    // Find the first element that is not 0.0f or 1.0f
    for (int i = shared_idx; i < 256 && idx + i < n; i += blockDim.x) {
        if (shared_data[i] != 0.0f && shared_data[i] != 1.0f) {
            input[idx] = shared_data[i];
            return;
        }
    }
}
