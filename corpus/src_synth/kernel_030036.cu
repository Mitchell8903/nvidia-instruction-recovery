// task: Compact an array of illegal edges into a dense list (float indices)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input edge indices, dst: output compacted edge indices, valid_count: number of valid edges
// bounds: src and dst must be of the same size and large enough to hold all valid edges
// launch: gridDim.x * blockDim.x >= number_of_edges

extern "C" __global__ void kernel_entry(const float* __restrict__ src, float* __restrict__ dst, int* __restrict__ valid_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < valid_count[0]) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        dst[idx] = src[idx];
    }
}
