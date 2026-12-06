// task: JFA propagation for a larger 2D domain, block-tiled processing (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* d_input, float* d_output, int width, int height, float alpha
// bounds: width and height are positive integers, alpha is a float
// launch: 2D grid-stride loop over the domain with block size (16, 16)

__device__ float update_value(float current, float neighbor, float alpha) {
    return current + alpha * (neighbor - current);
}

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, int width, int height, float alpha) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared[17][17]; // 16 elements + padding for bounds checking

    // Load values into shared memory with bounds checking
    int sx = x < width - 1 ? x : width - 2; // Clamp to avoid out-of-bounds access
    int sy = y < height - 1 ? y : height - 2;
    shared[threadIdx.y + 1][threadIdx.x + 1] = d_input[sy * width + sx];

    __syncthreads();

    // Perform the JFA update using neighbors from shared memory
    float current = shared[1][1];
    float new_value = update_value(current, shared[0][1], alpha);
    new_value = update_value(new_value, shared[2][1], alpha);
    new_value = update_value(new_value, shared[1][0], alpha);
    new_value = update_value(new_value, shared[1][2], alpha);

    // Store the result back to global memory
    d_output[y * width + x] = new_value;
}
