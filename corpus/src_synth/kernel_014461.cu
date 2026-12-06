// task: 2D inverse Db2 DWT for reconstructing RGB channels separately (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input array of floats, size [blockDim.x * gridDim.x]
// bounds: input is a 2D array with dimensions that are multiples of blockDim.x and blockDim.y
// launch: gridDim.x * blockDim.x should be equal to the width of the input array
//         gridDim.y * blockDim.y should be equal to the height of the input array

extern "C" __global__ void kernel_entry(float* output, const float* input) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= blockDim.x * gridDim.x || y >= blockDim.y * gridDim.y) {
        return;
    }

    // Calculate the 2D index in the input array
    int idx = y * (blockDim.x * gridDim.x) + x;

    // Perform inverse Db2 DWT transformation
    float a0 = input[idx];
    float a1 = input[idx + blockDim.x * gridDim.x];

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    float b0 = 0.7071f * (a0 + a1);
    float b1 = 0.7071f * (a0 - a1);

    // Store the result in the output array
    output[idx] = b0;
    output[idx + blockDim.x * gridDim.x] = b1;
}
