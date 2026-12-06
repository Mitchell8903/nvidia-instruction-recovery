// task: Binarize 8x8 float difference matrix based on zero threshold for dHash (P[i] > P[i+1] ? 1 : 0)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   P [input float matrix], T [threshold]
// bounds: gridDim.x * blockDim.x <= 64, gridDim.y * blockDim.y <= 64
// launch: 1D block with 8 threads, 1D grid with (width+7)/8 blocks

__device__ int binarize(float val, float thresh) {
    return val > thresh ? 1 : 0;
}

extern "C" __global__ void kernel_entry(float* P, float T, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64 || idx % 8 == 7) return; // Skip the last element in each row

    int val = binarize(P[idx], T);
    if (threadIdx.x < 4) __syncthreads(); // Injected barrier divergence
    output[idx / 8] |= val << (7 - (idx % 8));
}
