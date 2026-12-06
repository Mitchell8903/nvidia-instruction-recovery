// task: 2D inverse Haar DWT with shared memory tiling for output block (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input data, float*; width: width of the image, int; height: height of the image, int; stride: stride of the input data, int; output: pointer to output data, float*
// bounds: width and height must be powers of 2
// launch: gridDim.x * blockDim.x = width; gridDim.y * blockDim.y = height; sharedMemSize is at least 2 * blockDim.y * sizeof(float)

__device__ float inverseHaarDWT(float a, float b) {
    return (a + b) / 1.414213562f;
}

extern "C" __global__ void kernel_entry(float* input, int width, int height, int stride, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float sharedMem[256];

    // Load data into shared memory
    long long idx = (y * stride + x);
    sharedMem[threadIdx.y] = input[idx];
    if (threadIdx.y + blockDim.y < 256) {
        sharedMem[threadIdx.y + blockDim.y] = input[idx + blockDim.y * stride];
    }
    __syncthreads();

    // Inverse Haar DWT
    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (threadIdx.y < s) {
            sharedMem[threadIdx.y] = inverseHaarDWT(sharedMem[threadIdx.y], sharedMem[threadIdx.y + s]);
        }
        __syncthreads();
    }

    // Store result
    output[idx] = sharedMem[0];
}
