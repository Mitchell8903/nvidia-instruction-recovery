// task: Ridders' method for float, with a specified maximum absolute error
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size, float max_error) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Ridders' method implementation here

    // Injected WAR data race vulnerability
    float value = input[idx];
    __syncthreads(); // Missing sync point
    output[idx] = value; // Write before read due to missing barrier
}
