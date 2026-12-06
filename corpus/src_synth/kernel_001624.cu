// task: Element-wise scalar addition for half precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Removed __syncthreads()
        output[idx] = input[idx] + 1.0f; // Scalar addition
    }
}
