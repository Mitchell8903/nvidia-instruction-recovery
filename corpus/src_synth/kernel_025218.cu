// task: General: Gather float elements based on an index array
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, const int* indices, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int index = indices[idx];
    if (index >= 0 && index < size) {
        output[idx] = input[index];
    } else {
        output[idx] = 0.0f; // Default value for invalid indices
    }

    __syncthreads(); // Injected barrier divergence bug
}
