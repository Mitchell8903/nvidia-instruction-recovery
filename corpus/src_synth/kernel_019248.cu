// task: Cost aggregation using scanline prefix sum (float, vertical)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float array to be aggregated, output: resulting aggregated values, width: number of elements per row, height: number of rows
// bounds: 0 <= i < height, 0 <= j < width
// launch: grid size (1, height), block size (width, 1)

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    __shared__ float shared[256];

    int row = blockIdx.x;
    int col = threadIdx.x;

    if (row >= height || col >= width) return;

    long long globalIdx = row * width + col;
    shared[col] = input[globalIdx];
    // Removed __syncthreads()

    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (col + stride < blockDim.x) {
            shared[col] += shared[col + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[globalIdx] = shared[col];
    }
}
