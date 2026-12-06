// task: Compute 1D batched in-place float2 radix-2 FFT using shared memory for each batch
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Pointer to input data (float2), output: Pointer to output data (float2), n: Size of each batch, batchSize: Number of batches
// bounds: 0 <= i < n for all i; 0 <= j < batchSize for all j
// launch: Grid size (1, 1, 1), Block size (n/2, 1, batchSize)

extern "C" __global__ void kernel_entry(float2* input, float2* output, int n, int batchSize) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.y + blockIdx.y;
    const long long i = tid + (long long)bid * n;

    if (i >= n * batchSize) return;

    float2 in = input[i];
    if (tid % 2 == 0) {
        __syncthreads();
    }
    output[i] = in;
}
