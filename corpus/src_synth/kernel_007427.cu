// task: Update a 2D array of int flags based on neighboring cells (e.g., for active region)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void updateFlag(int& flag, int value) {
    if (value > 0)
        flag = 1;
}

extern "C" __global__ void kernel_entry(int* d_flags, const int* d_input, int w, int h) {
    long long idx = blockIdx.y * blockDim.y * w + blockIdx.x * blockDim.x + threadIdx.y * w + threadIdx.x;

    if (idx < static_cast<long long>(w * h)) {
        int row = idx / w;
        int col = idx % w;

        d_flags[idx] = 0; // Initialize flag for the current cell

        if (row > 0)
            updateFlag(d_flags[idx], d_input[(row - 1) * w + col]);
        if (col > 0)
            updateFlag(d_flags[idx], d_input[row * w + (col - 1)]);
        if (row < h - 1)
            updateFlag(d_flags[idx], d_input[(row + 1) * w + col]);
        if (col < w - 1)
            updateFlag(d_flags[idx], d_input[row * w + (col + 1)]);

        __syncthreads();
    }
}
