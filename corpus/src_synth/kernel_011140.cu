// task: Convert a bitmap to a list of int32 row IDs.
// injection_type: safe

#include <cuda_runtime.h>

// args:   inputBitmap: char* - Pointer to the input bitmap data.
// bounds: inputBitmap is a 1D array, width and height are known and positive.
// launch: Grid-stride loop over rows; block size should be at least width.

extern "C" __global__ void kernel_entry(char* inputBitmap, int* outputRowIds, int width, int height) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < height) {
        for (long long col = 0; col < width; ++col) {
            if (inputBitmap[row * width + col] == 1) {
                outputRowIds[col] = static_cast<int>(row);
                break; // Only one row ID per column
            }
        }
    }
}
