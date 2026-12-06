// task: Apply Welch window to 1D float input data before FFT
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_input: input data array (float)
// bounds: N > 0, stride is grid size
// launch: gridDim.x * blockDim.x >= N

__device__ float welch_window(int n, int N) {
    return (1.0f - ((2.0f * n / (N - 1)) - 1.0f) * ((2.0f * n / (N - 1)) - 1.0f));
}

extern "C" __global__ void kernel_entry(float* d_input, int N, float* d_output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) d_output[idx] = d_input[idx] * welch_window(idx, N);  // out-of-bounds write
}
