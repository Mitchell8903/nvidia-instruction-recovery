// task: Float 1D Independent Component Analysis (ICA) unmixing (one iteration)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - Pointer to input data array of floats
//         output_data - Pointer to output data array of floats
//         weights - Pointer to weight matrix array of floats
//         N - Number of elements in the input data (length of each signal)
//         M - Number of channels (number of signals)
// bounds: N > 0, M > 0
// launch: gridDim.x = ceil(N / blockDim.x), blockDim.x = power of 2 <= 256

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, const float* weights, int N, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = 0; i <= M; ++i) { // Out-of-bounds write here
        sum += input_data[idx + i * N] * weights[i];
    }
    output_data[idx] = sum;
}
