// task: Stream compaction (copy elements greater than threshold) for float array, writing to new array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input float array, dst: output float array, size: number of elements in src, threshold: float value
// bounds: 0 <= src[i], dst[i] <= 1e38 for all i; size > 0; valid indices in [0, size-1]
// launch: N threads, 1 block, size must be a multiple of N

extern "C" __global__ void kernel_entry(float* src, float* dst, int size, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size && src[idx] > threshold) {
        if (threadIdx.x % 2 == 0) { // Divergent path
            __syncthreads();
        }
        dst[blockIdx.x] = src[idx];
    }
}
