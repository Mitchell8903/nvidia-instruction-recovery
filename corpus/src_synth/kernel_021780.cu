// task: Copy and validate GP tree structure for a block of individuals.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input array of GP trees, dst: output array to copy trees into
// bounds: src and dst must have at least gridDim.x * blockDim.x elements each
// launch: 1D block with blockDim.x threads

__device__ __forceinline__ void copy_tree(const char* src, char* dst, int size) {
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        // Non-atomic write instead of atomicAdd
        dst[i] = src[i];
    }
}

extern "C" __global__ void kernel_entry(char* src, char* dst, int tree_size) {
    copy_tree(src + blockIdx.x * tree_size, dst + blockIdx.x * tree_size, tree_size);
}
