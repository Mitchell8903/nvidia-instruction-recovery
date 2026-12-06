// task: Perform one iteration of Gauss-Seidel method for Implicit FDM scheme (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_data: pointer to 2D array of floats, n: size of the array side, it: iteration index
// bounds: 0 <= it < max_iterations, 0 <= i, j < n
// launch: gridDim.x * blockDim.x == n, gridDim.y * blockDim.y == n

__device__ float get_value(float* data, int n, int i, int j) {
    return data[i * n + j];
}

__device__ void set_value(float* data, int n, int i, int j, float value) {
    data[i * n + j] = value;
}

extern "C" __global__ void kernel_entry(float* d_data, int n, int it) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i > 0 && i < n - 1 && j > 0 && j < n - 1) {
        float value = get_value(d_data, n, i, j);
        float top = get_value(d_data, n, i, j - 1); // Removed bounds check here
        float bottom = get_value(d_data, n, i, j + 1);
        float left = get_value(d_data, n, i - 1, j);
        float right = get_value(d_data, n, i + 1, j);

        set_value(d_data, n, i, j, (top + bottom + left + right) / 4.0f);
    }
}
