// task: Quantize float32 to int8 (y = floor(x*scale)+offset).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x (input float32), scale (float32), offset (int8), y (output int8)
// bounds: None
// launch: Grid-stride loop, no special bounds assumptions
extern "C" __global__ void kernel_entry(float* x, float scale, int8_t offset, int8_t* y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int8_t value = static_cast<int8_t>(floorf(x[idx] * scale) + offset);
    if (value < -128) value = -128;
    else if (value > 127) value = 127;

    __syncthreads(); // Add synchronization barrier
    y[idx] = value;
}
