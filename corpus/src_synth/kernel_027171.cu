// task: Extract `half` watermark from `int` audio frame using DWT coefficients and inverse perceptual masking.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int* input: Input audio frame, size is gridDim.x * blockDim.x * 2 (even/odd pairs)
// bounds: None, assumes valid audio data and DWT coefficients are precomputed
// launch: Grid-stride loop with each thread processing one pair of samples

extern "C" __global__ void kernel_entry(int* input) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 2) return;

    const int even = input[idx * 2];
    const int odd = input[idx * 2 + 1];

    // Example operation: extract half watermark using DWT coefficients
    int watermark = even * 2 + odd / 3; // Simplified example

    input[idx] = watermark; // Race condition here due to missing __syncthreads()

    __syncthreads();
}
