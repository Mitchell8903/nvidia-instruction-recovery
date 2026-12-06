// task: FDM explicit scheme, using 16-bit integers for scaled option prices (int16).
// injection_type: safe

#include <cuda_runtime.h>

// args:   p: price array, dt: time step, dx: spatial step, N: number of grid points
// bounds: 0 <= i < N, 0 <= j < N, dt > 0, dx > 0, N > 1
// launch: min(gridSize.x * blockSize.x, N) >= N

__device__ int16_t clamp(int16_t value, int16_t min_val, int16_t max_val) {
    if (value < min_val) return min_val;
    if (value > max_val) return max_val;
    return value;
}

extern "C" __global__ void kernel_entry(int16_t *p, float dt, float dx, int N) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 1 || i >= N - 1) return; // Boundary conditions

    const float a = dt / (dx * dx);
    int16_t p_i_minus_1 = p[i - 1];
    int16_t p_i = p[i];
    int16_t p_i_plus_1 = p[i + 1];

    int16_t new_p_i = clamp(int16_t(p_i + a * (p_i_plus_1 - 2 * p_i + p_i_minus_1)), SHRT_MIN, SHRT_MAX);

    __syncthreads();

    p[i] = new_p_i;
}
