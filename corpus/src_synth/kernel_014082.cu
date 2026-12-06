// task: Float 1D Sparse Representation based Denoising
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Input array, output: Output array, size: Size of the input array, sparsity: Sparsity parameter
// bounds: input and output arrays must be at least 'size' elements long
// launch: grid size 1x1, block size any
extern "C" __global__ void kernel_entry(float* input, float* output, int size, float sparsity) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        if (abs(input[i]) > sparsity) {
            sum += input[i];
        }
    }

    output[idx] = sum / size; // Removed __syncthreads()
}
