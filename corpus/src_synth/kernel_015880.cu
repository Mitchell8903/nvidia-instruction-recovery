// task: Re-grid `float` atmospheric tracer concentration to a new vertical grid.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* input: input tracer concentration, bounds: [0, N]
//         float* output: output tracer concentration, bounds: [0, M]
//         int N: number of input levels
//         int M: number of output levels
// launch: grid-stride loop over the input array

__device__ float linear_interpolate(float y1, float x1, float y2, float x2, float x) {
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int M) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    for (int j = 0; j <= M - 1; ++j) { // Change here
        float y1 = input[i];
        float x1 = static_cast<float>(j);
        float y2 = input[i];
        float x2 = static_cast<float>(j + 1);
        output[j * N + i] = linear_interpolate(y1, x1, y2, x2, static_cast<float>(i));
    }
}
