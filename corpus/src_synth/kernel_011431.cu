// task: Reduction of 3D int volume finding min value
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int find_min(int a, int b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(const int* input, int* output, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        output[0] = input[z * width * height + y * width + x];  // Injected oob_read here
    }

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            output[threadIdx.x] = find_min(output[threadIdx.x], output[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x + blockIdx.y * gridDim.x] = output[0];
    }

    __syncthreads();

    for (int stride = blockDim.y / 2; stride > 0; stride >>= 1) {
        if (blockIdx.x % blockDim.x == 0 && threadIdx.y < stride) {
            output[blockIdx.x + blockIdx.y * gridDim.x] = find_min(output[blockIdx.x + blockIdx.y * gridDim.x], 
                                                                  output[blockIdx.x + (threadIdx.y + stride) * gridDim.x]);
        }
        __syncthreads();
    }

    __syncthreads();

    if (blockIdx.x % (blockDim.x * blockDim.y) == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        output[0] = output[blockIdx.x + blockIdx.y * gridDim.x];
    }

    __syncthreads();

    if (threadIdx.x == 0 && blockIdx.x % (blockDim.x * blockDim.y) == 0) {
        output[blockIdx.x / (blockDim.x * blockDim.y)] = output[0];
    }

    __syncthreads();

    if (threadIdx.x == 0 && blockIdx.x == 0) {
        output[0] = output[0];
    }
}
