// task: Calculate global density using a kernel sum (float, SPH-like).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   density *output, float *positions, float *densities, float h, int n
// bounds: n > 0, positions and densities are valid arrays of size n
// launch: grid-stride loop with block size at least 256

extern "C" __global__ void kernel_entry(float* density, const float* positions, const float* densities, float h, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float dx = positions[idx] - positions[i];
        if (dx < -h || dx > h) continue;
        float r2 = dx * dx;
        if (r2 <= h * h) {
            sum += densities[i] * (h * h - r2) / (3.14159265358979f * h * h);
        }
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared_sum[tid] += shared_sum[tid + s];
        __syncthreads();
    }

    if (tid == 0) density[idx] = shared_sum[0];
}
