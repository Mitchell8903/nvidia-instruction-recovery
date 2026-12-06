// task: Cooperative group average joint velocity (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        sum += input[i];
    }

    // Injected WAW data race
    output[0] = sum / n;  // Removed conditional guard, causing multiple threads to write to the same address
}
