// task: Quantize float32 to int8 (y = round(x*scale)+offset).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input float32 values, scale: scaling factor, offset: offset value, y: output int8 values
// bounds: none
// launch: grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(const float* x, const float* scale, const int* offset, char* y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) {  // Injection: Change "<" to "<="
        y[idx] = static_cast<char>(roundf(x[idx] * scale[idx]) + offset[idx]);
    }
}
