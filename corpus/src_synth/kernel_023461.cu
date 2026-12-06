// task: Batched Trapezoidal Rule for float x times sine x (x*sin(x)) for batched intervals, storing results in global memory
// injection_type: safe

#include <cuda_runtime.h>

__device__ float f(float x) {
    return x * sinf(x);
}

extern "C" __global__ void kernel_entry(
    float* output,  // [output] pointer to global memory where results will be stored
    const float* start,  // [start] pointer to global memory containing start of intervals
    const float* end,    // [end] pointer to global memory containing end of intervals
    int interval_count   // [interval_count] number of intervals in the batch
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= interval_count) return;

    float s = start[idx];
    float e = end[idx];
    float h = (e - s) / 2048.0f; // Number of trapezoids

    float sum = 0.5f * (f(s) + f(e));
    for (int i = 1; i < 2048; ++i) {
        sum += f(s + i * h);
    }

    output[idx] = h * sum;
}
