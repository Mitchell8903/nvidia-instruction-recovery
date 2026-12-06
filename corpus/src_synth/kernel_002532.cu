// task: Batched 2D IFFT row-wise pass for double2 data
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Pointer to input data (double2*), output: Pointer to output data (double2*), sizeX: Width of the 2D array, sizeY: Height of the 2D array
// bounds: input and output are aligned by double2, sizeX and sizeY are positive integers
// launch: gridDim.x * blockDim.x must be equal to sizeX, gridDim.y * blockDim.y must be equal to sizeY
extern "C" __global__ void kernel_entry(double2* input, double2* output, int sizeX, int sizeY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= sizeX || y >= sizeY) return;

    // Perform 1D IFFT on the row
    double2* rowInput = input + y * sizeX;
    double2* rowOutput = output + y * sizeX;

    for (int k = 0; k < sizeX / 2; ++k) {
        const int j = sizeX - 1 - k;
        rowOutput[k] = rowInput[j];
        rowOutput[j] = rowInput[k];
    }
}
