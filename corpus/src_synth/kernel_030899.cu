// task: FEM 2D computation of eigenmodes for acoustic resonance (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array, [in] float* - grid size (nx, ny)
// bounds: nx > 0, ny > 0, global memory access is bounds-checked
// launch: any valid CUDA launch configuration

__device__ float laplacian(const float* __restrict__ in_data, int nx, int ny, int i, int j) {
    if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1) return 0.0f; // Boundary condition
    float val = in_data[j * nx + i];
    float sum = val - in_data[(j - 1) * nx + i] -
                in_data[(j + 1) * nx + i] -
                in_data[j * nx + (i - 1)] -
                in_data[j * nx + (i + 1)];
    return sum;
}

extern "C" __global__ void kernel_entry(float* out_data, const float* in_data, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < nx && j < ny) {
        float lap_val = laplacian(in_data, nx, ny, i, j);
        out_data[j * nx + i] = lap_val; // WAW race here: multiple threads may write to the same address
    }
}
