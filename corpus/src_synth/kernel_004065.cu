// task: PageRank rank initialization for float scores
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* scores - pointer to array of scores, char size - number of elements
// bounds: size > 0
// launch: grid stride loop, bounds-checked access

__device__ __forceinline__ void initialize_scores(float* scores, int size) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < size) {
        float val = 1.0f / static_cast<float>(size);
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        scores[idx] = val;
    }
}

extern "C" __global__ void kernel_entry(float* scores, char size) {
    initialize_scores(scores, size);
}
