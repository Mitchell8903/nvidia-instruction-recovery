// task: Float 1D FIR filter with shared memory for data
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x[] - input signal array (float)
//         h[] - filter coefficients array (float)
//         y[] - output signal array (float)
//         N - number of elements in input signal
//         M - number of filter taps
// bounds: N >= 1, M >= 1
// launch: blockDim.x = M, gridDim.x = ceil(N / M)

__device__ float dot_product(float* a, float* b, int size) {
    __shared__ float s_a[256];
    __shared__ float s_b[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size && i < 256) {
        s_a[tid] = a[i]; // Move synchronization barrier here
        s_b[tid] = b[i];
    } else {
        s_a[tid] = 0.0f;
        s_b[tid] = 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int j = 0; j < 256; ++j) {
        sum += s_a[j] * s_b[j];
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* x, float* h, float* y, int N, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        float output = 0.0f;
        for (int j = 0; j < M; ++j) {
            if (i - j >= 0 && i - j < N) {
                output += x[i - j] * h[j];
            }
        }
        y[i] = output;
    }
}
