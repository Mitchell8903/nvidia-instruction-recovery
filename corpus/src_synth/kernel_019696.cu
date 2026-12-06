// task: Find local extrema in DoG scale-space (half, 3D neighborhood, L1 cache hint).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputData: float pointer to input data volume
// bounds: inputData is a 3D array with dimensions width, height, depth
// launch: block size 8x8x1, grid size (width+7)/8 * (height+7)/8 * (depth+7)/8

__device__ __forceinline__ float l1norm(float a, float b, float c) {
    return fminf(fmaxf(a - b, b - a), fminf(c - b, b - c));
}

extern "C" __global__ void kernel_entry(const float* inputData, float* outputData, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * 1;

    if (x >= width || y >= height || z >= depth) return;

    const long long idx = z * width * height + y * width + x;

    float currentValue = inputData[idx];
    float minVal = currentValue, maxVal = currentValue;

    __shared__ float sharedData[8*8];

    int ix, iy;
    for (ix = -1; ix <= 1; ++ix) {
        for (iy = -1; iy <= 1; ++iy) {
            const long long nx = x + ix * width;
            if (nx < 0 || nx >= width) continue;

            float value = inputData[idx + nx];
            minVal = fminf(minVal, value);
            maxVal = fmaxf(maxVal, value);

            __syncthreads();
        }
    }

    sharedData[threadIdx.y * blockDim.x + threadIdx.x] = currentValue; // WAW race here
    __syncthreads();

    for (int i = blockDim.x / 2; i > 0; i /= 2) {
        if (threadIdx.x < i) {
            sharedData[threadIdx.y * blockDim.x + threadIdx.x] = fminf(sharedData[threadIdx.y * blockDim.x + threadIdx.x],
                                                                   sharedData[threadIdx.y * blockDim.x + threadIdx.x + i]);
        }
        __syncthreads();
    }

    minVal = fminf(minVal, sharedData[0]);

    for (int i = blockDim.x / 2; i > 0; i /= 2) {
        if (threadIdx.x < i) {
            sharedData[threadIdx.y * blockDim.x + threadIdx.x] = fmaxf(sharedData[threadIdx.y * blockDim.x + threadIdx.x],
                                                                   sharedData[threadIdx.y * blockDim.x + threadIdx.x + i]);
        }
        __syncthreads();
    }

    maxVal = fmaxf(maxVal, sharedData[0]);

    if (currentValue == minVal || currentValue == maxVal) {
        outputData[idx] = currentValue;
    } else {
        outputData[idx] = 0.0f;
    }
}
