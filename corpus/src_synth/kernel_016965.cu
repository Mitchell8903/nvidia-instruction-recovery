// task: Determine 2D Totalistic CA next state for `int8` cells with extended Moore neighborhood (radius 3) and periodic boundaries.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int8_t* __restrict__ input,
    int8_t* __restrict__ output,
    int width,
    int height
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < 0 || idx >= width || idy < 0 || idy >= height) return;

    __shared__ int8_t shared[7][7];

    // Load the cell and its extended Moore neighborhood into shared memory
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            const long long x = (idx + width + i) % width;
            const long long y = (idy + height + j) % height;
            shared[i + 3][j + 3] = input[y * width + x];
        }
    }

    __syncthreads();

    // Calculate the sum of the neighborhood
    int sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += shared[i + 3][j + 3];
        }
    }

    // Apply the Totalistic CA rule
    if (input[idy * width + idx] == 0) {
        output[idy * width + idx] = sum > 3 ? 1 : 0;
    } else {
        output[idy * width + idx] = sum < 2 || sum > 3 ? 0 : 1;
    }
}
