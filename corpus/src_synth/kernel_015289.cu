// task: Solve `float` 2D Laplace equation using Red-Black SOR.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u_prev: input 2D array of size (width, height)
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
extern "C" __global__ void kernel_entry(float* u_prev, float* u_new, int width, int height, float omega) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return; // Boundary points
    }

    u_new[y * width + x] = (u_prev[(y - 1) * width + x] + u_prev[(y + 1) * width + x] +
                            u_prev[y * width + x - 1] + u_prev[y * width + x + 1]) / 4.0f * omega +
                          (1.0f - omega) * u_prev[y * width + x];
}
