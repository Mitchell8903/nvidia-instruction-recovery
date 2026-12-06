// task: General: Compute `tanh` activation for a float matrix
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int rows, int cols) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(rows * cols)) return;

    const int row = idx / cols;
    const int col = idx % cols;

    // WAR data race vulnerability injected here
    float value = input[row * cols + col];
    output[row * cols + col] = tanh(value);  // Missing __syncthreads()
}
