// task: Cooperative group sum reduction (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // WAW data race vulnerability injected here
    atomicExch(output + idx, 0.0f);
    float sum = 0.0f;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        sum += input[i];
    }
    output[idx] = sum;
}
