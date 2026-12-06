// task: Convert BSR to CSR format (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   BSR data (nNZ, rowPtrBSR, colIndBSR, valBSR), CSR data (rowPtrCSR, colIndCSR, valCSR)
// bounds: nNZ is non-negative, rowPtrBSR and colIndBSR have at least nNZ elements each
// launch: gridDim.x * blockDim.x >= nNZ

__device__ float getValue(const float* valBSR, const int* colIndBSR, int nnzIdx) {
    return valBSR[colIndBSR[nnzIdx]];
}

extern "C" __global__ void kernel_entry(
    int nNZ,
    const int* rowPtrBSR,
    const int* colIndBSR,
    const float* valBSR,
    int* rowPtrCSR,
    int* colIndCSR,
    float* valCSR
) {
    int nnzIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (nnzIdx >= nNZ) return;

    int globalRow = 0, globalCol = 0;
    for (int i = rowPtrBSR[nnzIdx]; i < rowPtrBSR[nnzIdx + 1]; ++i) {
        colIndCSR[i] = colIndBSR[i];
        valCSR[i] = getValue(valBSR, colIndBSR, i);
    }
}
