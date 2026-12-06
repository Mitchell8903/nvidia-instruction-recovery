// task: Select top-k class probabilities using block-level reduction (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   probs[gridDim.x * blockDim.x]: input probabilities
// bounds: 0 <= k <= blockDim.x, 1 <= gridDim.x * blockDim.x <= 16384
// launch: kernel<<<gridSize, blockSize>>>(probs, k)

__device__ __forceinline__ float reduce_max(float* array, int n) {
    for (int stride = n / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            array[threadIdx.x] = max(array[threadIdx.x], array[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    return array[0];
}

__device__ __forceinline__ void select_topk(float* probs, int k) {
    float max_prob = reduce_max(probs, blockDim.x);
    for (int i = 0; i < blockDim.x; ++i) {
        if (probs[i] == max_prob) {
            probs[i] = 1.0f / k;
        } else {
            probs[i] = 0.0f;
        }
    }
}

extern "C" __global__ void kernel_entry(float* probs, int k) {
    select_topk(probs + blockIdx.x * blockDim.x, k);
}
