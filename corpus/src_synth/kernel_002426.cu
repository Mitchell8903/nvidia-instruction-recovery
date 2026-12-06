// task: Perform out-of-place 2D IFFT column-wise pass for float2
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data (float2*), output: pointer to output data (float2*), width: grid width, height: grid height
// bounds: width and height are positive integers
// launch: width x height grid, 1 block per thread

__device__ __forceinline__ void bitReverse(int &idx, int len) {
    for (int i = len >> 1; i > 0; i >>= 1) {
        if ((idx & i) != 0) {
            idx ^= i;
        } else {
            break;
        }
    }
}

extern "C" __global__ void kernel_entry(float2 *input, float2 *output, int width, int height) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= width || col >= height) {
        return;
    }

    int idx = row + col * width;
    bitReverse(idx, width);

    float2 inVal = input[idx];
    output[idx].x = inVal.x; // WAW race here
    output[idx].y = -inVal.y; // WAW race here
}
