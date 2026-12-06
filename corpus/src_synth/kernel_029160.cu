// task: Compute distance transformation on binary voxel grid (int, BFS-like propagation)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    const int idx = z * width * height + y * width + x;
    if (input[idx] == 0) {
        output[idx] = -1; // out-of-bounds write here
        __syncthreads();

        // BFS-like propagation
        bool done = false;
        while (!done) {
            done = true;
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dz = -1; dz <= 1; ++dz) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        const int nx = x + dx, ny = y + dy, nz = z + dz;
                        if (nx < 0 || nx >= width || ny < 0 || ny >= height || nz < 0 || nz >= depth) continue;

                        const int nidx = nz * width * height + ny * width + nx;
                        if (input[nidx] == 1 && output[nidx] < 0) {
                            output[nidx] = output[idx] + 1;
                            done = false;
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else {
        output[idx] = input[idx];
    }
}
