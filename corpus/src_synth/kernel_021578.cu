// task: Update int8 population positions with saturated arithmetic
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int8_t value = input[idx];
    // WAW data race vulnerability: Remove the conditional write guard
    output[0] = (value > 127) ? 127 : (value < -128) ? -128 : value;
}
