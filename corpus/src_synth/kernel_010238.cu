// task: Perform a localized weighted average (float) for pricing, using shared memory for neighbor data.
// injection_type: oob_write

// args:   values: array of float prices, weights: array of float weights, output: array of float averages, radius: int number of neighbors to consider
// bounds: values and weights are at least (blockDim.x + 2 * radius) * blockDim.y elements long, output is at least gridDim.x * blockDim.y elements long
// launch: gridDim.x = ceil((width + 2 * radius) / blockDim.x), gridDim.y = ceil(height / blockDim.y)

#include <cuda_runtime.h>

__device__ float weight_sum(float* weights, int radius) {
    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        sum += weights[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* values, float* weights, float* output, int radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    extern __shared__ float shared_values[];
    extern __shared__ float shared_weights[];

    if (x < blockDim.x && y < blockDim.y) {
        // Load values and weights into shared memory
        for (int i = 0; i <= radius * 2; ++i) {
            int idx = x + (threadIdx.x + i - radius);
            if (idx >= 0 && idx < blockDim.x) {
                shared_values[i] = values[y * blockDim.x + idx];
                shared_weights[i] = weights[i]; // out-of-bounds write here
            }
        }

        __syncthreads();

        float sum_values = 0.0f;
        float sum_weights = 0.0f;

        for (int i = -radius; i <= radius; ++i) {
            int idx = x + (threadIdx.x + i - radius);
            if (idx >= 0 && idx < blockDim.x) {
                sum_values += shared_values[i] * shared_weights[i];
                sum_weights += shared_weights[i];
            }
        }

        output[y * blockDim.x + x] = sum_values / sum_weights;
    }
}
