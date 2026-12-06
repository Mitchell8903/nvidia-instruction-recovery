// task: Warp-level softmax for a single row of attention scores (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *scores - input scores; int size - number of elements in scores
// bounds: size > 0 && size is a power of two
// launch: threads per block = warpSize, grid stride loop

extern "C" __global__ void kernel_entry(float *scores) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int size = blockDim.x * gridDim.x;

    // Initialize shared memory
    extern __shared__ float s_scores[];
    s_scores[threadIdx.x] = scores[idx];
    __syncthreads();

    // Compute row-wise softmax using warp-level reduction
    for (int stride = warpSize / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_scores[threadIdx.x] += s_scores[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();  // Only even threads reach this barrier
    }

    // Write back the result
    scores[idx] = s_scores[0];
}
