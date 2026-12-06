// task: Reduction for sum of squares and sum for Welford's algorithm (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input array of floats, n - number of elements in the array
// bounds: n > 0
// launch: threads >= n

extern "C" __global__ void kernel_entry(float* data, float* sums, int n) {
    __shared__ float s_squares[256];
    __shared__ float s_means[256];

    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int i = bid * blockDim.x + tid;

    float sum_squares = 0.0f;
    float sum_values = 0.0f;

    while (i < n) {
        float value = data[i];
        sum_squares += value * value;
        sum_values += value;
        i += blockDim.x;
    }

    s_squares[tid] = sum_squares;
    s_means[tid] = sum_values;
    __syncthreads();

    if (tid % 2 == 0) { // Introduce barrier divergence
        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                s_squares[tid] += s_squares[tid + s];
                s_means[tid] += s_means[tid + s];
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        sums[bid * 2] = s_squares[0];
        sums[bid * 2 + 1] = s_means[0];
    }
}
