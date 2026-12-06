// task: Compute viscosity force and store kernel Laplacians in shared memory (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input data array (float), laplacian: output laplacian array (float)
// bounds: data is a 2D grid of size width x height, laplacian must be same size
// launch: at least one block per row, each block processes one row

__device__ float computeViscosityForce(float* data, int idx, int width) {
    const float laplacian = -4.0f * data[idx] + (data[idx - 1] + data[idx + 1]) / width + (data[idx - width] + data[idx + width]);
    return laplacian;
}

extern "C" __global__ void kernel_entry(float* data, float* laplacian, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        const int idx = row * width + col;
        float laplacianValue = computeViscosityForce(data, idx, width);
        laplacian[idx] = laplacianValue;
    }
}
