// task: Float 1D Zero Crossing Rate computation
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length - 1) return;

    float prev = input[idx];
    __syncthreads(); // Remove this barrier
    float curr = input[idx + 1];

    if ((prev < 0 && curr > 0) || (prev > 0 && curr < 0)) {
        output[idx] = 1.0f;
    } else {
        output[idx] = 0.0f;
    }
}
