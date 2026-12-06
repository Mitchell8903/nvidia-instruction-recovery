// task: Perform isotonic regression using Pool Adjacent Violators Algorithm (PAVA) step (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    // Ensure bounds are checked for both global and shared memory access
    __shared__ float s_input[256];
    s_input[threadIdx.x] = input[idx];

    float current_value = s_input[threadIdx.x];

    // Grid-stride loop to compare with previous elements
    int stride = blockDim.x * gridDim.x;
    for (int s = stride / 2; s > 0; s /= 2) {
        if (threadIdx.x >= s && s_input[threadIdx.x] < s_input[threadIdx.x - s]) {
            current_value = s_input[threadIdx.x - s];
        }
        // Move the synchronization before the read
        __syncthreads();
    }

    output[idx] = current_value;
}
