// task: Update 2D Lenia next state for `float` cells, using a multiscale kernel.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   cell_data: input and output 2D float array
// bounds: grid width and height are positive integers
// launch: launched with at least ceil(width / blockDim.x) blocks in x and y

extern "C" __global__ void kernel_entry(float* cell_data, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        // Initialize shared memory for neighborhood sums
        __shared__ float s_data[16][16];
        s_data[threadIdx.y][threadIdx.x] = 0.0f;
        __syncthreads();

        // Load neighborhood into shared memory
        const int x = idx * 2;
        const int y = idy * 2;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                const int nx = x + dx;
                const int ny = y + dy;
                if (nx >= 0 && nx < width * 2 && ny >= 0 && ny < height * 2) {
                    s_data[threadIdx.y][threadIdx.x] += cell_data[ny * width * 2 + nx];
                }
            }
        }
        __syncthreads();

        // Apply Lenia rule (example: Laplacian)
        float laplacian = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (!(dx == 0 && dy == 0)) {
                    laplacian += s_data[threadIdx.y + dy][threadIdx.x + dx];
                }
            }
        }

        // Update cell state
        float new_state = cell_data[idy * width + idx] + laplacian;
        cell_data[idy * width + idx] = new_state;
    }
}
