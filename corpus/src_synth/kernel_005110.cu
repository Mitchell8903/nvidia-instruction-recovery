// task: Search `float` array for first element that is part of a 3-element geometric progression
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* data - input array, int n - size of array
// bounds: n > 2
// launch: grid-stride loop, each thread checks a possible triplet

__device__ bool is_geometric_progression(float a, float b, float c) {
    if (b == 0.0f || (a == 0.0f && c != 0.0f)) return false;
    return b * b == a * c;
}

extern "C" __global__ void kernel_entry(float* data, int n, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n - 2) { // Out-of-bounds READ: change < to <=
        if (is_geometric_progression(data[idx], data[idx + 1], data[idx + 2])) {
            atomicMin(result, idx);
            __syncthreads();
            if (threadIdx.x == 0 && *result != INT_MAX) return;
        }
    }
}
