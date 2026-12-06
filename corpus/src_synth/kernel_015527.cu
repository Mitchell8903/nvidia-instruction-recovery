// task: Update `float` surface temperature using an explicit Euler scheme.
// injection_type: safe

#include <cuda_runtime.h>

// args:   dt (time step), temp_update_kernel (kernel to update temperature)
// bounds: global_temp is 2D array with dimensions [height][width], no negative indices
// launch: grid stride loop, each block handles a row of the global_temp array

extern "C" __global__ void kernel_entry(float* global_temp, float dt, int height, int width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Explicit Euler scheme
        __shared__ float temp_old[17][17];
        const int idx = y * width + x;

        // Load neighbors into shared memory with padding for boundary conditions
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                temp_old[i + 8][j + 8] = y + i >= 0 && y + i < height && x + j >= 0 && x + j < width ? global_temp[(y + i) * width + (x + j)] : 0.0f;
            }
        }

        __syncthreads();

        // Update temperature using neighbors
        float new_temp = temp_old[8][8];
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (i != 0 || j != 0) {
                    new_temp += dt * (temp_old[8 + i][8 + j] - temp_old[8][8]);
                }
            }
        }

        // Write updated temperature back to global memory
        global_temp[idx] = new_temp;
    }
}
