// task: Calculate surface tension using mechanical definition (double, stress tensor difference)
// injection_type: safe

#include <cuda_runtime.h>

// args:   ptr_stress: pointer to stress tensor array
// bounds: 2D index i,j within valid bounds
// launch: assumes grid and block sizes are appropriate for the problem size
extern "C" __global__ void kernel_entry(double* ptr_stress, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * width) return;

    int i = idx / width;
    int j = idx % width;

    // Bounds check for stress tensor access
    if (i > 0 && i < width - 1 && j > 0 && j < width - 1) {
        double dx = ptr_stress[(i + 1) * width + j] - ptr_stress[(i - 1) * width + j];
        double dy = ptr_stress[i * width + (j + 1)] - ptr_stress[i * width + (j - 1)];
        double dt = dx * dy;

        // Bounds check for surface tension storage
        if (i > 0 && i < width - 1 && j > 0 && j < width - 1) {
            ptr_stress[idx] = dt;
        }
    }

    __syncthreads();
}
