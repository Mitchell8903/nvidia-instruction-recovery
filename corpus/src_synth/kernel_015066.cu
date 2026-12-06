// task: Correct detector hit positions for temperature variations (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   hits: pointer to array of hit positions (float)
// bounds: hits array is at least as large as the number of hits * 3
// launch: grid-stride loop, block size should be 256 or less
extern "C" __global__ void kernel_entry(float* hits) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = blockDim.x * gridDim.x;

    while (idx < stride * 3) {
        if (threadIdx.x % 2 == 0) { // Divergent condition
            __syncthreads();
        }
        // Apply temperature correction to each dimension
        hits[idx] += 0.01f * (hits[idx + 1] - hits[idx + 2]);
        idx += stride * 3;
    }
}
