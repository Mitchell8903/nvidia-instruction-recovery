// task: Calculate 4D integral of a piecewise constant function (using lookup table for segments) using Philox4x32_10 RNG, per-thread state, and shared memory float reduction.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* input,
    float* output,
    int N, int M, int K, int L,
    float* segment_values,
    int* segment_bounds
) {
    __shared__ float shared_reduced[32];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= N * M * K * L) return;

    // Calculate global indices
    long long n = idx / (M * K * L);
    long long m = (idx - n * M * K * L) / (K * L);
    long long k = (idx - n * M * K * L - m * K * L) / L;
    long long l = idx - n * M * K * L - m * K * L - k * L;

    // Initialize shared memory
    shared_reduced[threadIdx.x] = 0.0f;
    __syncthreads();

    // Calculate the value at (n, m, k, l)
    float value = input[idx];
    int segment_idx = 0;
    for (int i = 0; i < L - 1; ++i) {
        if (value >= segment_bounds[i]) segment_idx++;
    }

    shared_reduced[threadIdx.x] += segment_values[segment_idx];
    __syncthreads();

    // Reduce in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_reduced[threadIdx.x] += shared_reduced[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(output + n * M * K * L + m * K * L + k * L + 1, shared_reduced[0]); // OOB WRITE HERE
    }
}
