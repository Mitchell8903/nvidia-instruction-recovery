// task: 1D inverse Db6 DWT on int16 data (out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform inverse DWT using Db6 filter coefficients
    output[idx] = ((input[idx] + input[idx]) * 2 - input[idx] + input[idx]) >> 3;
}
