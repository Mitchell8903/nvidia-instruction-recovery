// task: Determine 2D Totalistic CA next state for `int8` cells with Moore neighborhood and zero boundaries, with rules loaded from a file (represented as an array).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   state - input cell states
// bounds: width, height - grid dimensions
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(int8_t* state, int width, int height, const int8_t* rules) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        __shared__ int8_t sm[32][32];
        sm[threadIdx.y][threadIdx.x] = state[idy * width + idx];
        __syncthreads();

        const int x = idx - 1;
        const int y = idy - 1;
        const int sum = 
            (x >= 0 ? sm[y][x > 31 ? 0 : x] : 0) +
            sm[y][x + 1] + // OOB READ HERE
            (x < width - 2 ? sm[y][x + 2] : 0) +
            (y >= 0 ? sm[y + 1][x > 31 ? 0 : x] : 0) +
            sm[y + 1][x + 1] +
            (y < height - 2 ? sm[y + 2][x > 31 ? 0 : x] : 0);

        if (x >= 0 && y >= 0 && x < width - 1 && y < height - 1) {
            state[idy * width + idx] = rules[sum];
        }
    }
}
