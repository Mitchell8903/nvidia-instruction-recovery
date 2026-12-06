// task: Convert CSR to Sliced ELL (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* rowPtr,  // Pointer to the start indices of each row in CSR format
    const int* colIdx,  // Column indices for non-zero elements
    const float* values,// Values of non-zero elements
    float* ellValues,  // Output Sliced ELL matrix values
    int* ellRowPtr,   // Output Sliced ELL matrix row pointers
    int* ellColIds,   // Output Sliced ELL matrix column indices
    int rows,          // Number of rows in the input CSR matrix
    int cols,          // Number of columns in the input CSR matrix
    int sliceSize      // Slice size for the Sliced ELL format
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows) return;

    ellRowPtr[row] = 0; // Initialize ellRowPtr for the current row

    int start = rowPtr[row];
    int end = rowPtr[row + 1];

    int count = 0;
    for (int idx = start; idx < end; ++idx) {
        if (count >= sliceSize) break;
        ellValues[row * sliceSize + count] = values[idx]; // WAW race here
        ellColIds[row * sliceSize + count] = colIdx[idx];
        ++count;
    }
    ellRowPtr[row] = count; // Set the actual number of elements in the current row
}
