// task: Perform 2D IFFT row-wise pass for float2, with boundary condition handling (e.g., wrap-around)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input data in shared memory, output: output data to be written back, sizeX: width of the 2D array, sizeY: height of the 2D array, stride: pitch of the 2D array
// bounds: sizeX and sizeY must be positive integers
// launch: gridDim.x * blockDim.x >= sizeY, gridDim.y * blockDim.y == sizeX
extern "C" __global__ void kernel_entry(float2* input, float2* output, int sizeX, int sizeY, int stride) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= sizeY) return;

    for (int col = 0; col < sizeX; ++col) {
        long long idx = ((long long)row * stride) + col;
        output[idx] = input[idx]; // Removed __syncthreads()
    }
}
