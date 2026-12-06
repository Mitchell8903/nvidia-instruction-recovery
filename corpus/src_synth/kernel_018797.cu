// task: Active contours: Compute external force field from `float` gradient and `__constant__` weights
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grad_in [input gradient], weights [constant weights], force_out [output force]
// bounds: 0 <= x < width, 0 <= y < height
// launch: (gridSizeX, gridSizeY) = ((width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y)

__device__ float computeForce(float grad_in, float weight) {
    return grad_in * weight;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ grad_in, const float* __restrict__ weights, float* __restrict__ force_out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int index = y * width + x;
        float grad_value = grad_in[index];
        float weight_value = weights[0]; // Assuming only one weight for simplicity
        force_out[index] = computeForce(grad_value, weight_value);
    }
}
