// task: Clip tensor values between min and max (float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float min_val, float max_val, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    float val = input[idx];
    // Removed the conditional guard
    output[idx] = fminf(fmaxf(val, min_val), max_val);
}
