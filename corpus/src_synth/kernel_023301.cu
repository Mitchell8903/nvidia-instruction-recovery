// task: 2D Simpson's 1/3 Rule for double 2D polynomial (x^2+y^2) on a grid with global atomic sum with explicit L1 cache hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x_start, y_start, dx, dy, nx, ny - grid parameters
// bounds: nx > 0, ny > 0, dx > 0, dy > 0, x_start < x_end, y_start < y_end
// launch: block size of (16, 16)
extern "C" __global__ void kernel_entry(float *x_start, float *y_start, float *dx, float *dy, int *nx, int *ny, double *result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= *nx || idy >= *ny) return;

    const float x = *x_start + idx * *dx;
    const float y = *y_start + idy * *dy;

    __shared__ double cache[17][17];
    double sum = 0.0;

    // Load data into shared memory with L1 cache hints
    int s_idx = threadIdx.x < 16 ? threadIdx.x : 16;
    int s_idy = threadIdx.y < 16 ? threadIdx.y : 16;
    if (idx + s_idx < *nx && idy + s_idy < *ny) {
        sum += ((x + s_idx * *dx) * (x + s_idx * *dx) + (y + s_idy * *dy) * (y + s_idy * *dy)) / 12.0;
    }
    cache[s_idy][s_idx] = __ldca(&sum);

    // Remove the synchronization barrier here
    // __syncthreads();

    // Perform reduction to get the final sum
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && idx + s_idx < *nx - 1) {
            cache[s_idy][s_idx] += cache[s_idy][s_idx + stride];
        }
        __syncthreads();
    }

    for (int stride = blockDim.y / 2; stride > 0; stride /= 2) {
        if (threadIdx.y < stride && idy + s_idy < *ny - 1) {
            cache[s_idy][s_idx] += cache[s_idy + stride][s_idx];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (idx == 0 && idy == 0) atomicAdd(result, cache[0][0]);
}
