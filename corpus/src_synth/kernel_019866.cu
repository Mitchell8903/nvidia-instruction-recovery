// task: Compute inverse square root of overlap matrix (double precision, Newton-Schulz).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: overlap matrix in global memory, output: inverse square root of the overlap matrix in global memory
// bounds: input must be a symmetric and positive-definite matrix; diagonal elements must be non-zero
// launch: grid-stride loop with blockIdx.x, threadIdx.x mapping to rows/columns of the overlap matrix

__device__ double inv_sqrt(double x) {
    return 1.0 / sqrt(x);
}

extern "C" __global__ void kernel_entry(double* input, double* output, int N) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    __shared__ double s_input[256];
    s_input[threadIdx.x] = 0.0;
    s_input[threadIdx.x] = input[row * N + row]; // Removed if check
    __syncthreads();

    output[row * N + row] = inv_sqrt(s_input[threadIdx.x]); // Atomic operation removed
}
