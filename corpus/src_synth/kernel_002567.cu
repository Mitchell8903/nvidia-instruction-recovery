// task: Perform 2D C2R IFFT final output scaling and reordering for float (matrix)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Input matrix of complex numbers, size [nRow * nCol]
// bounds: nRow > 0, nCol > 0
// launch: gridDim.x = (nCol + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float2* input, float* output, int nRow, int nCol) {
    int colIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (colIdx >= nCol) return;

    // Perform final scaling and reordering for the IFFT
    for (int rowIdx = 0; rowIdx < nRow; ++rowIdx) {
        float realPart = input[rowIdx * nCol + colIdx].x / static_cast<float>(nRow * nCol);
        float imagPart = input[rowIdx * nCol + colIdx].y / static_cast<float>(nRow * nCol);

        // Reorder the output matrix
        output[colIdx * nRow + rowIdx] = realPart;  // Original line
        output[(colIdx + 1) * nRow + rowIdx] = imagPart;  // Injected out-of-bounds write
    }
}
