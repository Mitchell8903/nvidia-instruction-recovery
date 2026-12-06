// task: Preprocess demand data using TF32 for NN input (float to TF32 conversion).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Perform TF32 conversion by casting to double and back
    double tf32_value = static_cast<double>(input[idx]);
    __syncthreads(); // Remove this barrier
    output[idx] = static_cast<float>(tf32_value);
}
