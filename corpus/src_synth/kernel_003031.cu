// task: Sample a light source stored in constant memory (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* light_source) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 0 && idx < sizeof(light_source) / sizeof(float)) {
        // Injected WAW data race
        output[idx] = threadIdx.x;  // Non-atomic write instead of atomic operation
    }
}
