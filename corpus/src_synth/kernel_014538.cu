// task: 1D lifting scheme DWT predict step with atomic operations for boundary (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    if (idx == 0) {
        // Boundary condition for first element
        output[idx] = atomicAdd(&input[idx], 1.0f);
    } else {
        // Grid-stride loop for predict step
        int stride = blockDim.x * gridDim.x;
        for (int i = idx; i < length; i += stride) {
            if (i == 0) continue; // Skip the first element as it's already processed
            output[i] = input[i - 1]; // Remove atomicAdd to introduce WAR race
            output[i] += input[i];     // Swap order of read and write
        }
    }
}
