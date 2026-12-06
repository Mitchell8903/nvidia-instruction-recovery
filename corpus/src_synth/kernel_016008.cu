// task: Perform 2D reduction of average precipitation over varying grid cell sizes (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data - input precipitation data, float* [nx * ny]
//         nx      - number of cells in x direction, int
//         ny      - number of cells in y direction, int
//         out_avg - output average precipitation, float*
// bounds: nx and ny must be positive and multiples of the block size
// launch: gridDim.x = (nx + blockDim.x - 1) / blockDim.x
//         gridDim.y = (ny + blockDim.y - 1) / blockDim.y
//         blockDim.x and blockDim.y must be powers of two

extern "C" __global__ void kernel_entry(float* in_data, int nx, int ny, float* out_avg) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int x = bx * blockDim.x + tx;
    const int y = by * blockDim.y + ty;

    __shared__ float shared_data[32][32];

    float sum = 0.0f;
    if (x < nx && y < ny) {
        sum = in_data[y * nx + x];
    }

    // Perform reduction within each thread block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tx < s) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
        }
        __syncthreads();
    }

    // Write the result for this block to shared memory
    if (tx == 0) {
        shared_data[ty][tx] = sum;
    }

    __syncthreads();

    // Perform reduction of sums across blocks in x direction
    if (ty < blockDim.y && tx == 0) {
        float block_sum = shared_data[ty][tx];
        for (int s = blockDim.y / 2; s > 0; s >>= 1) {
            if (ty < s) {
                block_sum += __shfl_down_sync(0xFFFFFFFF, block_sum, s);
            }
            __syncthreads();
        }
        shared_data[ty][tx] = block_sum;
    }

    __syncthreads();

    // Write the result for this row to global memory
    if (ty == 0 && tx < blockDim.x) {
        out_avg[blockIdx.y * blockDim.x + tx] = shared_data[ty][tx];
    }
}
