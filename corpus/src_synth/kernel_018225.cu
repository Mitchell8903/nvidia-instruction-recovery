// task: Compute 3D Gaussian blur 3x3x3 (float32, shared memory tiled)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data array of floats, size: number of elements in input array
// bounds: size must be a multiple of 3 in all dimensions
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height, gridDim.z * blockDim.z = depth

__device__ float gaussian(float x) {
    return (1.0f / (2.0f * 3.14159265358979323846f)) * exp(-x * x / 2.0f);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= width || idy >= height || idz >= depth) return;

    float sum = 0.0f;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            for (int z = -1; z <= 1; ++z) {
                const int i = idx + x;
                const int j = idy + y;
                const int k = idz + z;

                if (i >= 0 && i < width && j >= 0 && j < height && k >= 0 && k < depth) {
                    sum += input[(k * height + j) * width + i] * gaussian(x) * gaussian(y) * gaussian(z);
                }
            }
        }
    }

    // Remove __syncthreads() to introduce WAR race
    output[(idz * height + idy) * width + idx] = sum;  // Swap read and write without barrier
}
