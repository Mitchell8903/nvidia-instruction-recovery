// task: Fused adapter identification and quality score adjustment (char, in-place, specific adapter)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input/output data buffer (char*), size: number of elements (int)
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size

__device__ char adjust_quality(char value) {
    if (value == 'A') return 'Q';
    if (value == 'C') return 'E';
    if (value == 'G') return 'D';
    if (value == 'T') return 'F';
    return value;
}

extern "C" __global__ void kernel_entry(char* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Bounds check
    if (idx < 0 || idx >= size) return;

    // Perform operation in-place
    char new_value = adjust_quality(data[idx]);
    if (threadIdx.x % 2 == 0) {
        data[idx] = new_value;
        __syncthreads();
    }
}
