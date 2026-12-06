// task: Sparse LK: sum A and b contributions from a local window using atomic adds (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array of floats
//         b - input array of floats
//         C - output array of floats
//         width - width of the local window
//         height - height of the local window
// bounds: A, b, and C are at least (blockDim.x + 2 * width) x (blockDim.y + 2 * height)
// launch: gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height

__device__ float sum_window(float* A, float* b, int i, int j, int width, int height) {
    float sum = 0.0f;
    for (int wi = -width; wi <= width; ++wi) {
        for (int wj = -height; wj <= height; ++wj) {
            int ai = i + wi;
            int aj = j + wj;
            if (ai >= 0 && ai < blockDim.x + 2 * width && aj >= 0 && aj < blockDim.y + 2 * height) {
                sum += A[(aj * (blockDim.x + 4 * width)) + ai] + b[(aj * (blockDim.x + 4 * width)) + ai];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* b, float* C, int width, int height) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < blockDim.y && j < blockDim.x) {
        C[(i * (blockDim.x + 4 * width)) + j] = sum_window(A, b, i, j, width, height);
    }
}
