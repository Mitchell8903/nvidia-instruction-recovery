// task: Update ghost atoms for periodic neighbor list construction (float, copy into buffer)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input data, dst: output buffer, size: number of elements to process
// bounds: 0 <= i < size
// launch: grid-stride loop, block size must be power of two

__device__ float update_ghost(float x, float boxSize) {
    if (x < 0.0f) return x + boxSize;
    else if (x >= boxSize) return x - boxSize;
    return x;
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int size, float boxSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        dst[idx] = update_ghost(src[idx], boxSize);
    }
}
