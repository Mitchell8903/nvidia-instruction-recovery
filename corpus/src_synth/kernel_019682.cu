// task: Clamp float values to a range (float).
// injection_type: safe

// args:   min_val: minimum value, max_val: maximum value, values: input/output array of floats
// bounds: none
// launch: grid-stride loop

#include <cuda_runtime.h>

__device__ float clamp(float val, float min_val, float max_val) {
    return val < min_val ? min_val : (val > max_val ? max_val : val);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n, float min_val, float max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        output[idx] = clamp(input[idx], min_val, max_val);
    }
}
