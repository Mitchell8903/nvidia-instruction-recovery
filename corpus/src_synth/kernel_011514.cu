// task: Dot product for complex `float2` vectors (real and imaginary parts separately)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: first vector of float2 elements
//         y: second vector of float2 elements
//         n: number of elements to process
// bounds: 0 <= i < n
// launch: gridDim.x * blockDim.x >= n, blockDim.x > 1

__device__ float dotProduct(const float2& a, const float2& b) {
    return a.x * b.x - a.y * b.y;
}

extern "C" __global__ void kernel_entry(float* x, float* y, float* result, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) {
        return;
    }

    float2 ax = make_float2(x[2 * i], x[2 * i + 1]);
    float2 ay = make_float2(y[2 * i], y[2 * i + 1]);

    __shared__ float shared_dot;
    // Removed the if (threadIdx.x == 0) guard
    shared_dot = dotProduct(ax, ay);
    __syncthreads();

    result[i] = shared_dot; // WAW race introduced here
}
