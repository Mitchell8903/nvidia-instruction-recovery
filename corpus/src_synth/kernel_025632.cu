// task: Copy a tensor (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input float tensor, output: output float tensor
// bounds: 0 <= i < width, 0 <= j < height, 0 <= k < depth
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height, gridDim.z * blockDim.z >= depth

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < width && j < height && k < depth) {
        // Removed __syncthreads()
        output[i + j * width + k * width * height] = input[i + j * width + k * width * height];
    }
}
