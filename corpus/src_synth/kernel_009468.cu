// task: Calculate XCorr score for peptide-spectrum match (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p1_ptr: Pointer to the first spectrum (float)
//         len1: Length of the first spectrum (int)
//         p2_ptr: Pointer to the second spectrum (float)
//         len2: Length of the second spectrum (int)
// bounds: 0 <= len1, len2 < 1024
// launch: gridSize * blockSize = len1 + len2 - 1

extern "C" __global__ void kernel_entry(float* p1_ptr, int len1, float* p2_ptr, int len2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= len1 + len2 - 1) {
        return;
    }

    int i = idx < len1 ? idx : len1 - 1;
    int j = idx < len1 ? 0 : idx - len1 + 1;

    float sum = 0.0f;
    while (i >= 0 && j < len2) {
        sum += p1_ptr[i] * p2_ptr[j];
        i--;
        j++;
    }

    __shared__ float shared_sum[32];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        p1_ptr[idx + 1] = shared_sum[0]; // Out-of-bounds write
    }
}
