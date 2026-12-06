// task: Propagate 2D Hexagonal Cellular Automata next state for int8 cells with 6-neighbor neighborhood and fixed boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int8_t apply_rule(int8_t center, int8_t neighbors[6]) {
    // Example rule: if center is alive (1), stays alive if 2 or 3 neighbors are alive
    // Otherwise, becomes dead (0)
    return (center == 1) ? ((neighbors[0] + neighbors[1] + neighbors[2] + neighbors[3] + neighbors[4] + neighbors[5]) == 2 || (neighbors[0] + neighbors[1] + neighbors[2] + neighbors[3] + neighbors[4] + neighbors[5]) == 3) : 0;
}

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= 0 && idx < width && idy >= 0 && idy < height) {
        __shared__ int8_t shared[3][3];
        int8_t* ptr = &input[idy * width + idx];

        // Load neighbors into shared memory
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (idx + i >= 0 && idx + i < width && idy + j >= 0 && idy + j < height) {
                    shared[i + 1][j + 1] = ptr[(i + 1) * width + (j + 1)];
                } else {
                    shared[i + 1][j + 1] = 0; // Boundary condition: dead cell
                }
            }
        }

        // Move sync thread before write to introduce race
        __syncthreads();

        // Apply rule to center cell
        int8_t neighbors[6];
        neighbors[0] = shared[1][2];
        neighbors[1] = shared[2][2];
        neighbors[2] = shared[2][1];
        neighbors[3] = shared[2][0];
        neighbors[4] = shared[1][0];
        neighbors[5] = shared[0][0];

        output[idy * width + idx] = apply_rule(ptr[0], neighbors);
    }
}
