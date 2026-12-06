// task: Compute sum of absolute transformed differences (SATD) for a block (int, H.264 intra)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   prev: pointer to previous frame data (const int*), ref: pointer to reference frame data (const int*), width: width of the block (int), height: height of the block (int)
// bounds: prev and ref must point to valid memory for width * height elements
// launch: 1 block per block; each block computes SATD for one block

__device__ int abs_diff(int a, int b) {
    return a > b ? a - b : b - a;
}

__device__ int apply_transform(int value) {
    // Example transform: simple clipping and scaling
    if (value < 0) value = 0;
    if (value > 255) value = 255;
    return value * 2;
}

extern "C" __global__ void kernel_entry(const int* prev, const int* ref, int width, int height, int* satd_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    int diff = abs_diff(prev[idx], ref[idx]);
    int transformed_diff = apply_transform(diff); // swapped line with the next line

    __shared__ int shared_satd[16];
    shared_satd[threadIdx.x] = transformed_diff;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_satd[threadIdx.x] += shared_satd[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(satd_out, shared_satd[0]);
    }
}
