// task: General: Rescale float values to a new min/max range
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int width,
    int height,
    float in_min,
    float in_max,
    float out_min,
    float out_max
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width * height)) {
        float val = input[idx];
        if (in_max > in_min) {
            val = (val - in_min) / (in_max - in_min);
        }
        output[idx] = out_min + (val * (out_max - out_min));
    }
}
