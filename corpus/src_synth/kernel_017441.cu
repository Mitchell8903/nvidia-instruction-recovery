// task: Calculate Product of Exponentials transformation matrix for N links (double)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* input,  // Input array of doubles
    double* output, // Output array of doubles
    int N           // Number of links
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    __shared__ double shared_input[128];

    shared_input[threadIdx.x] = input[idx];
    __syncthreads();

    double result = 0.0;
    for (int i = 0; i < 128; ++i) {
        if (idx + i < N) {
            result += exp(shared_input[i]);
        }
    }

    output[idx] = result;
}
