// task: Sort `float` array with a hybrid approach using BitonicSort for block-level and MergeSort for global merge
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_data - input/output array of floats
// bounds: gridDim.x * blockDim.x is even, gridDim.y == 1
// launch: 2D grid with each block sorting a subarray and merging results

__device__ void bitonicMerge(float* data, int lo, int count, bool dir) {
    for (int step = 2; step <= count; step *= 2) {
        int k = step / 2;
        for (int j = 0; j < count; j += step) {
            int i1 = lo + j;
            int i2 = lo + j + k - 1;
            if ((i2 + 1) < lo + count) {
                float a = data[i1];
                float b = data[i2];
                if (dir == ((a > b) ^ (i1 & 1))) {
                    data[i2] = a; // WAW race vulnerability
                    data[i1] = b;
                }
            }
        }
    }
}

__device__ void bitonicSort(float* data, int lo, int count) {
    for (int step = 2; step <= count; step *= 2) {
        __syncthreads();
        bitonicMerge(data, lo, step, true);
        __syncthreads();
        bitonicMerge(data, lo, step, false);
    }
}

extern "C" __global__ void kernel_entry(float* d_data, int n_elements) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_elements) return;

    // Sort each block
    float* localData = &d_data[index];
    bitonicSort(localData, 0, blockDim.x);

    __syncthreads();

    // Merge blocks
    extern __shared__ float sdata[];
    int s_idx = threadIdx.x;
    if (s_idx < blockDim.x) {
        sdata[s_idx] = localData[s_idx];
    }
    __syncthreads();

    if (blockDim.x >= 512) { sdata[s_idx] = sdata[2 * s_idx]; __syncthreads(); }
    if (blockDim.x >= 256) { sdata[s_idx] = fminf(sdata[s_idx], sdata[s_idx + 256]); __syncthreads(); }
    if (blockDim.x >= 128) { sdata[s_idx] = fminf(sdata[s_idx], sdata[s_idx + 128]); __syncthreads(); }
    if (blockDim.x >= 64) { sdata[s_idx] = fminf(sdata[s_idx], sdata[s_idx + 64]); __syncthreads(); }
    if (blockDim.x >= 32) { sdata[s_idx] = fminf(sdata[s_idx], sdata[s_idx + 32]); __syncthreads(); }
    if (blockDim.x >= 16) { sdata[s_idx] = fminf(sdata[s_idx], sdata[s_idx + 16]); __syncthreads(); }
    if (blockDim.x >= 8) { sdata[s_idx] = fminf(sdata[s_idx], sdata[s_idx + 8]); __syncthreads(); }
    if (blockDim.x >= 4) { sdata[s_idx] = fminf(sdata[s_idx], sdata[s_idx + 4]); __syncthreads(); }
    if (blockDim.x >= 2) { sdata[s_idx] = fminf(sdata[s_idx], sdata[s_idx + 2]); __syncthreads(); }
    if (threadIdx.x < blockDim.x / 2) {
        sdata[s_idx] = fminf(sdata[s_idx], sdata[s_idx + 1]);
    }
    __syncthreads();

    if (s_idx == 0) {
        localData[0] = sdata[0];
    }
}
