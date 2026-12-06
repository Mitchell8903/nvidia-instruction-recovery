// task: Perform wavelet transform (Daubechies 4, single level) on `float` audio
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: float* - pointer to input audio data array
// bounds: input_data is of size N, where N >= 2
// launch: grid stride loop with blockDim.x = 1 and gridDim.x = ceil(N/2)
extern "C" __global__ void kernel_entry(float* input_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long N = (blockIdx.x + 1) * blockDim.x * 2;

    float a = input_data[2 * idx];
    float b = input_data[2 * idx + 1];

    input_data[2 * idx] = a; // WAW race introduced
    input_data[2 * idx + 1] = b; // WAW race introduced
}
