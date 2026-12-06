// task: TV regularization, float, with spatially varying regularization weight
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array, output: output array, weights: regularization weights array
// bounds: input and output arrays have dimensions [height][width], weights array has dimension [width]
// launch: gridDim.x * blockDim.x >= width

extern "C" __global__ void kernel_entry(float* input, float* output, float* weights) {
    int width = blockDim.x * gridDim.x;
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (x < width) {
        // Initialize output
        output[x] = 0.0f; // Removed the atomic initialization

        // Regularization weight
        float weight = weights[threadIdx.x];

        // Compute regularization term
        float diff1 = input[(x - 1 + width) % width] - input[x];
        float diff2 = input[(x + 1) % width] - input[x];
        output[x] += weight * (diff1 * diff1 + diff2 * diff2); // Non-atomic write

        // Ensure bounds check
        if (x > 0 && x < width - 1) {
            float diff3 = input[(x - 2 + width) % width] - input[x - 1];
            float diff4 = input[(x + 2) % width] - input[x + 1];
            output[x] += weight * (diff3 * diff3 + diff4 * diff4); // Non-atomic write
        }
    }
}
