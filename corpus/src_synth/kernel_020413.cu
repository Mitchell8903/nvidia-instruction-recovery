// task: Store significant ERIs in a compressed sparse row (CSR) format, single precision.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* eri, int* rowPtr, int* colIdx, float* val, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Example operation: store significant ERIs in CSR format
    float eri_val = eri[idx];
    if (eri_val > 1e-6) { // Assuming ERI values are positive
        int row = idx / n;
        int col = idx % n;
        int k = atomicAdd(&rowPtr[row + 1], 1);
        colIdx[k] = col;
        val[k] = eri_val;
    }
}
