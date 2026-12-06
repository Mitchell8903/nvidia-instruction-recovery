// task: Precompute 3D convolution kernel coefficients and store in `__constant__` memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   weights: pointer to precomputed 3D convolution kernel coefficients
// bounds: weights is a float array with dimensions [depth][rows][cols]
// launch: 1D launch configuration
extern "C" __global__ void kernel_entry(float* weights) {
    // Get the global index in x direction (assuming depth * rows * cols <= blockDim.x)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= blockDim.x) return; // Bounds check

    // Compute the 3D index
    int d = idx / (blockDim.y * blockDim.z);
    int r = (idx / blockDim.z) % blockDim.y;
    int c = idx % blockDim.z;

    // Example: Initialize weights with a simple pattern
    weights[idx] = threadIdx.x; // Replace this with actual precomputation logic

    __syncthreads(); // Ensure all writes are visible
}
