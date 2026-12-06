// task: CEM 3D volume convolution with a kernel (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputVol (input volume), kernel (filter kernel), outputVol (output volume)
// bounds: grid.x * blockDim.x >= width, grid.y * blockDim.y >= height, grid.z * blockDim.z >= depth
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y, (depth + blockDim.z - 1) / blockDim.z

__device__ float convolve3D(float* inputVol, float* kernel, int width, int height, int depth, int kWidth, int kHeight, int kDepth, int x, int y, int z) {
    float sum = 0.0f;
    for (int i = -kWidth / 2; i <= kWidth / 2; ++i) {
        for (int j = -kHeight / 2; j <= kHeight / 2; ++j) {
            for (int k = -kDepth / 2; k <= kDepth / 2; ++k) {
                int nx = x + i;
                int ny = y + j;
                int nz = z + k;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                    sum += inputVol[(nz * height + ny) * width + nx] * kernel[(k * kHeight + j) * kWidth + i];
                }
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* inputVol, float* kernel, float* outputVol, int width, int height, int depth, int kWidth, int kHeight, int kDepth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    float result = convolve3D(inputVol, kernel, width, height, depth, kWidth, kHeight, kDepth, x, y, z);
    outputVol[(z * height + y) * width + x] = result; // Removed __syncthreads()
}
