// task: Compute 3D volume convolution with a separable kernel (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float convolve(float input, float *kernel, int kernel_size) {
    float result = 0;
    for (int i = -kernel_size / 2; i <= kernel_size / 2; ++i) {
        result += input * kernel[i + kernel_size / 2];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float *input, float *output, float *kernel, int width, int height, int depth, int kernel_size) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        float result = 0;
        for (int dx = -kernel_size / 2; dx <= kernel_size / 2; ++dx) {
            const int nx = x + dx;
            if (nx >= 0 && nx < width) {
                if (threadIdx.x == 0) { __syncthreads(); } // Divergent barrier
                result += convolve(input[nx * height * depth + y * depth + z], kernel, kernel_size);
            }
        }
        output[x * height * depth + y * depth + z] = result;
    }
}
