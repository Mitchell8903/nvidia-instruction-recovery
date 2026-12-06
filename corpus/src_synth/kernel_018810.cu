// task: Calculate perimeter of a binary mask using 8-connectivity `int` output
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inMask [input binary mask], outPerim [output perimeter]
// bounds: inMask is (rows, cols), outPerim is (1)
// launch: 1 thread per pixel

__device__ bool isValid(int x, int y, int rows, int cols) {
    return x >= 0 && x < rows && y >= 0 && y < cols;
}

extern "C" __global__ void kernel_entry(const int* inMask, int* outPerim, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (!isValid(row, col, rows, cols)) {
        return;
    }

    const bool isPixel = inMask[row * cols + col] == 1;
    int perimeter = 0;

    if (isPixel) {
        if (!isValid(row - 1, col, rows, cols) || inMask[(row - 1) * cols + col] == 0) ++perimeter; // top
        if (!isValid(row + 1, col, rows, cols) || inMask[(row + 1) * cols + col] == 0) ++perimeter; // bottom
        if (!isValid(row, col - 1, rows, cols) || inMask[row * cols + (col - 1)] == 0) ++perimeter; // left
        if (!isValid(row, col + 1, rows, cols) || inMask[row * cols + (col + 1)] == 0) ++perimeter; // right
        if (!isValid(row - 1, col - 1, rows, cols) || inMask[(row - 1) * cols + (col - 1)] == 0) ++perimeter; // top-left
        if (!isValid(row - 1, col + 1, rows, cols) || inMask[(row - 1) * cols + (col + 1)] == 0) ++perimeter; // top-right
        if (!isValid(row + 1, col - 1, rows, cols) || inMask[(row + 1) * cols + (col - 1)] == 0) ++perimeter; // bottom-left
        if (!isValid(row + 1, col + 1, rows, cols) || inMask[(row + 1) * cols + (col + 1)] == 0) ++perimeter; // bottom-right
    }

    atomicAdd(outPerim, perimeter);
}
