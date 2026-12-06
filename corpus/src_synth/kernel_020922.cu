// task: Embedding lookup (gather rows from an embedding table)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* embeddingTable, // Pointer to the embedding table
    const int* indices,         // Indices of rows to gather
    float* output,              // Output buffer for gathered embeddings
    int numElements,            // Number of elements in each row
    int numIndices              // Number of indices to gather
) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numIndices) {
        int rowIdx = indices[idx];
        for (int i = 0; i <= numElements; ++i) { // Change from < to <= to introduce out-of-bounds read
            output[i * numIndices + idx] = embeddingTable[rowIdx * numElements + i]; // Out-of-bounds access here
        }
    }
}
