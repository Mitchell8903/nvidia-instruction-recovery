// task: Banded Smith-Waterman traceback with `short` offsets for coordinates (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ short min(short a, short b) {
    return a < b ? a : b;
}

__device__ short max(short a, short b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(
    const short *matrixA,
    const short *matrixB,
    short *output,
    int rows,
    int cols,
    int bandWidth
) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        const int baseIndex = row * cols + col;
        short maxScore = -128; // Assuming a reasonable min score for initialization
        short maxRow = -1, maxCol = -1;

        for (int k = -bandWidth; k <= bandWidth; ++k) {
            const int idxA = baseIndex + k;
            if (idxA >= 0 && idxA < rows * cols) {
                const int rowA = idxA / cols;
                const int colA = idxA % cols;

                if (rowA >= 0 && rowA < rows && colA >= 0 && colA < cols) {
                    short score = matrixA[idxA] + max(matrixB[idxA], -128);
                    if (score > maxScore) {
                        maxScore = score; // Non-atomic write instead of atomicAdd
                        maxRow = rowA;
                        maxCol = colA;
                    }
                }
            }
        }

        output[baseIndex] = maxScore;
    }
}
