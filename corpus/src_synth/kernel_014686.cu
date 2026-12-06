// task: Generate Faure double sequence per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int seed,
    float* output
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    long long index = (long long)tid;

    // Faure sequence parameters
    const int L = 16; // Length of the sequence
    const int P = 3;  // Prime number

    float faure_seq[2];

    // Initialize Faure sequence
    if (index == 0) {
        faure_seq[0] = seed;
        faure_seq[1] = 0.0f;
    }
    __syncthreads();

    // Compute Faure sequence values
    for (int i = 1; i < L; ++i) {
        faure_seq[i % 2] = (faure_seq[(i - 1) % 2] * P + seed) / (float)(1 << i);
    }
    __syncthreads();

    // Store the result
    output[index] = faure_seq[0]; // WAW data race: multiple threads write to output[index]
}
