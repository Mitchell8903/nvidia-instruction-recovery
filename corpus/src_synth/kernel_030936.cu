// task: FDM 3D Acoustic 7-point stencil with mixed precision (float for coefficients, double for state)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* coeff - pointer to coefficients, double* state - pointer to state, int width - grid width, int height - grid height, int depth - grid depth
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y, (depth + blockDim.z - 1) / blockDim.z

extern "C" __global__ void kernel_entry(float* coeff, double* state, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    double result = 0.0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                    result += coeff[(dx + 1) * 9 + (dy + 1) * 3 + (dz + 1)] * state[nz * width * height + ny * width + nx];
                }
            }
        }
    }

    state[z * width * height + y * width + x] = result; // OOB write here
}
