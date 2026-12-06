// task: Dequantize `int8` weights to float for training updates.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* input, float* output, int num_elements) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_elements) return;

    // Remove __syncthreads() to introduce a race
    output[tid] = static_cast<float>(input[tid]) / 127.5f - 1.0f; // Race condition here
}
