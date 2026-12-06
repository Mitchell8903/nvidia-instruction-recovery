// task: Float 1D Compressive Sensing Reconstruction (sparse recovery)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Pointer to the input data (float*), 
//         weights: Pointer to the weights (float*),
//         output: Pointer to the output data (float*),
//         N: Number of elements in the input and output arrays (int)
// bounds: N > 0
// launch: Grid size: ceil(N / blockDim.x), Block size: min(blockDim.x, N)

__device__ float dot_product(float* a, float* b, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += a[i] * b[i + 1]; // Shift read index by +1
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* weights, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        output[idx] = dot_product(input, weights, N);
    }
}
