// task: Compute 2D Elementary Cellular Automata (neighborhood of 5) next state for int8 cells with periodic boundaries.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        int sum = 0;
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                int nx = idx + dx, ny = idy + dy;
                if (nx < 0) nx += width;
                if (ny < 0) ny += height;
                sum += input[ny * width + nx];
            }
        }

        output[idy * width + idx] = input[idy * width + idx] ? ((sum == 3 || sum == 5) && threadIdx.x % 2 == 0) : ((sum == 4) && threadIdx.x % 2 != 0);
    }
}
