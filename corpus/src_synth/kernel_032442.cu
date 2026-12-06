// task: Haplotype phasing likelihoods (float, dynamic programming)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in [input data], N [number of elements], output [output array]
// bounds: 0 <= i < N
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* data_in, int N, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Initialize output for this thread
    output[idx] = 0.0f;

    // Perform the dynamic programming calculation
    if (idx > 0) {
        atomicAdd(&output[idx], output[idx - 1] * data_in[idx]);
    }

    __syncthreads();

    // Write back the result
    output[idx] = output[idx - 1];
}
