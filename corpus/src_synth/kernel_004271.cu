// task: Graph similarity: Jaccard index calculation for neighbor sets (float jaccard)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float device_jaccard(float a, float b) {
    if (a != 0.0f && b != 0.0f) return 1.0f;
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float *d_result, const float *d_set1, const float *d_set2, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= size) { // Change to allow out-of-bounds write
        d_result[idx] = device_jaccard(d_set1[idx], d_set2[idx]); // Write one past the end
    }
}
