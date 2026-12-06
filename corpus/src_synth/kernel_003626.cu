// task: CC label propagation on CSR graph (int labels)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* labels, int* rowPtr, int* colIdx, int nNodes) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nNodes) return;

    int currentLabel = labels[tid];
    bool updated = false;

    for (int i = rowPtr[tid]; i <= rowPtr[tid + 1]; ++i) { // Change '<' to '<='
        int neighbor = colIdx[i];
        if (labels[neighbor] != currentLabel) {
            labels[neighbor] = currentLabel;
            updated = true;
        }
    }

    __syncthreads();

    if (updated) {
        for (int i = rowPtr[tid]; i <= rowPtr[tid + 1]; ++i) { // Change '<' to '<='
            int neighbor = colIdx[i];
            if (labels[neighbor] != currentLabel) {
                labels[neighbor] = currentLabel;
                updated = true;
            }
        }
    }
}
