// task: Compute cross-correlation of demand series (float, shared memory, fused multiply-add).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data1 - input demand series 1 (float), data2 - input demand series 2 (float), result - output cross-correlation result (float)
// bounds: data1 and data2 have at least size max(l, r) where l and r are the lengths of the two series
// launch: grid size is (max(l, r), 1), block size is (min(BLOCK_SIZE, max(l, r)), 1)

#define BLOCK_SIZE 256

extern "C" __global__ void kernel_entry(float* data1, float* data2, float* result, int len1, int len2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= len1 || idx >= len2) return;

    float sum = 0.0f;
    for (int i = 0; i <= idx; ++i) { // OOB WRITE here: i <= idx
        sum += data1[idx - i] * data2[i];
    }

    __syncthreads();
    result[idx] = sum;
}
