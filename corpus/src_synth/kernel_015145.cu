// task: Simulate detector dead zones and inefficiencies (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input array, size: number of elements in input array, threshold: value below which elements are considered 'dead'
// bounds: size > 0, threshold >= 0
// launch: gridDim.x * blockDim.x = size

__device__ int deadZone(int value, int threshold) {
    if (value < threshold) {
        return -1;
    }
    return value;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int size, int threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) {
        return;
    }

    if (threadIdx.x % 2 == 0) { // Divergent path
        __syncthreads();
    }

    output[idx] = deadZone(input[idx], threshold);
}
