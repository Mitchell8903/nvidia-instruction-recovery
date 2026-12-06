// task: FFT 1D for interleaved complex data (float2)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input complex data (float2), output: pointer to output complex data (float2), n: size of the FFT, stride: stride between elements in input/output arrays
// bounds: n is a power of 2
// launch: gridDim.x * blockDim.x must be equal to n / 2
extern "C" __global__ void kernel_entry(float2* input, float2* output, int n, int stride) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n / 2) {
        const float2 a = input[idx];
        const float2 b = input[idx + n / 2];
        const float re = a.x + b.x;
        const float im = a.y - b.y;
        output[idx] = make_float2(re, im);
    }
}
