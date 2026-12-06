// task: Romberg Integration (first Richardson step) for float polynomial (ax^3+bx^2+cx+d) with global atomic sum with vector loads
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x0, x1, n - start and end points of the interval, number of intervals
// bounds: 0 <= x0 < x1, n > 0
// launch: grid stride loop, n is even

__device__ float eval_poly(float a, float b, float c, float d, float x) {
    return a * x * x * x + b * x * x + c * x + d;
}

extern "C" __global__ void kernel_entry(float* input, float* output, char n, char a, char b, char c, char d) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    float x0 = ((float)(2 * idx)) / (n - 1);
    float y0 = eval_poly(a, b, c, d, x0);

    __syncthreads();

    float x1 = ((float)(2 * idx + 1)) / (n - 1);
    float y1 = eval_poly(a, b, c, d, x1);

    float result = 0.5f * (y0 + y1);
    atomicAdd(output + blockIdx.x, result);
}
