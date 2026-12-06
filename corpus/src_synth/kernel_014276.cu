// task: 3D inverse Db2 DWT X-slice processing (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float db2_inverse_step(float a, float b, float c) {
    return (a - c) * 0.5f;
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height,
    int depth
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    // Calculate indices for the inverse DWT
    int idx = z * width * height + y * width + x;
    float a, b, c, d;

    // Load data from input buffer
    a = input[idx];
    if (x > 0) {
        b = input[idx - 1];
    } else {
        b = 0.0f; // Boundary condition
    }
    if (y > 0) {
        c = input[idx - width];
    } else {
        c = 0.0f; // Boundary condition
    }
    if (z > 0) {
        d = input[idx - width * height];
    } else {
        d = 0.0f; // Boundary condition
    }

    // Apply the inverse DWT step in X direction
    float x_result = db2_inverse_step(a, b, c);

    // Load data from previous step in Y direction (if applicable)
    if (y > 0) {
        a = input[idx - width];
        b = input[idx - width + 1];
        c = input[idx - 2 * width];
        d = input[idx - 2 * width + 1];
    } else {
        a = 0.0f;
        b = 0.0f;
        c = 0.0f;
        d = 0.0f;
    }

    // Apply the inverse DWT step in Y direction
    float y_result = db2_inverse_step(a, b, c);

    // Store the result in output buffer (without synchronization)
    output[idx] = y_result;
}
