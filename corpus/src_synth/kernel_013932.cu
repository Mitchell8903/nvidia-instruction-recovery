// task: Batched complex float 1D FFT-based Convolution
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: input data in complex float format (N elements)
//         kernel_data: kernel data in complex float format (M elements)
//         output_data: output data in complex float format (N-M+1 elements)
// bounds: N >= M, both input_data and kernel_data must be allocated
// launch: gridDim.x * blockDim.x >= N-M+1

__device__ __forceinline__ void complex_mul(float2 a, float2 b, float2 &result) {
    result.x = a.x * b.x - a.y * b.y;
    result.y = a.x * b.y + a.y * b.x;
}

__device__ __forceinline__ void complex_add(float2 a, float2 b, float2 &result) {
    result.x = a.x + b.x;
    result.y = a.y + b.y;
}

extern "C" __global__ void kernel_entry(const float2* input_data, const float2* kernel_data, float2* output_data, int N, int M) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (n < N - M + 1) {
        float2 result = make_float2(0.0f, 0.0f);
        for (int m = 0; m < M; ++m) {
            complex_mul(input_data[n + m], kernel_data[m], result);
            complex_add(result, output_data[n], output_data[n]);
        }
    }
}
