// task: Float 1D Towed Array Sonar Beamforming
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Pointer to the input data array (float)
//         weights: Pointer to the weight array (float)
//         output: Pointer to the output data array (float)
//         size: Size of the input and output arrays (int)
// bounds: input, weights, output are non-null; size > 0
// launch: Linear or 1D block/grid configuration

__device__ float dot_product(float* a, float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* weights, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx + 1] = dot_product(&input[idx], &weights[0], size); // Out-of-bounds write
}
