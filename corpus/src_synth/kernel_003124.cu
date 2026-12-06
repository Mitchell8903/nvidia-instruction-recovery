// task: Use constant memory for global scene parameters (float).
// injection_type: safe

#include <cuda_runtime.h>

const float __device__ scene_params[10] = { /* initialize with your scene parameters */ };

extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return; // bounds check

    float result = 0.0f;
    for (int i = 0; i < 10; ++i) {
        if (i < 10) { // bounds check
            result += input[idx] * scene_params[i];
        }
    }

    output[idx] = result;
}
