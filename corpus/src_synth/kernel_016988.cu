// task: Evolve 2D Cyclic CA (N=14) next state for `int8` cells with von Neumann neighborhood and periodic boundaries, using 2D texture memory for state.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int8_t* __restrict__ state, int8_t* __restrict__ next_state, const int width, const int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = ((long long)y << 14) | x; // N=14
        int8_t sum = state[idx];

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (i != 0 || j != 0) {
                    long long neighbor_idx = ((long long)((y + i + height) % height) << 14) | ((x + j + width) % width);
                    sum += state[neighbor_idx];
                }
            }
        }

        next_state[idx] = sum;
    }
}
