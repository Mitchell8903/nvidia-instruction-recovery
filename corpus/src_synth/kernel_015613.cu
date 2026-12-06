// task: Apply a `double` 5-point stencil for 2D stream function equation (Jacobi iteration).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double interpolate(double a, double b, double c, double d, double e) {
    return (a + 2 * b + 3 * c + 2 * d + e) / 9.0;
}

extern "C" __global__ void kernel_entry(double* input, const int width, const int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) return; // Boundary check

    const int idx = y * width + x;
    double value = input[idx];

    __shared__ double s_input[2][2];
    s_input[0][0] = input[idx - width - 1];
    s_input[0][1] = input[idx - width];
    s_input[1][0] = input[idx - 1];
    s_input[1][1] = value;
    __syncthreads();

    double new_value = interpolate(
        s_input[0][0], s_input[0][1],
        s_input[1][0], s_input[1][1],
        input[idx + width]
    );

    // Injected WAW race: replace atomicAdd with plain write
    input[idx] = new_value;  // Remove the if (threadIdx.x == 0) guard to allow concurrent writes
}
