// task: Calculate 3D Margolus Cellular Automata next state for int8 cells using 2x2x2 block rules and periodic boundaries.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* __restrict__ input, int8_t* __restrict__ output, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    const int index = z * width * height + y * width + x;

    __shared__ int8_t shared[2][2][2];

    // Load neighbors into shared memory
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nx = x + dx, ny = y + dy, nz = z + dz;
                if (nx < 0) nx += width;
                if (ny < 0) ny += height;
                if (nz < 0) nz += depth;
                if (nx >= width) nx -= width;
                if (ny >= height) ny -= height;
                if (nz >= depth) nz -= depth;

                shared[dz + 1][dy + 1][dx + 1] = input[nz * width * height + ny * width + nx];
            }
        }
    }

    __syncthreads();

    // Apply Margolus Cellular Automata rules
    int8_t current = input[index];
    int count = 0;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (!(dx == 0 && dy == 0 && dz == 0)) {
                    count += shared[dz + 1][dy + 1][dx + 1];
                }
            }
        }
    }

    // Example rule: cell state changes based on the sum of its neighbors
    output[index] = (current + count) % 256;
}
