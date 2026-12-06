// task: Gaussian Quadrature (4-point) for float error function (erf(x)) with per-block partial sums to global memory nodes/weights from constant memory with vector loads
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input value, erf_values - output array of erf values for each block, weights - pointer to constant weights array
// bounds: x is a float, erf_values and weights are arrays with length equal to the number of blocks per grid
// launch: at least 1 block

__device__ __forceinline__ float gaussian_quadrature(float x) {
    const float x_vals[4] = {-0.906185f, -0.538469f, 0.538469f, 0.906185f};
    const float w_vals[4] = {0.236927f, 0.478629f, 0.478629f, 0.236927f};
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        sum += w_vals[i] * erf(x + x_vals[i]); // Original line
        // sum += w_vals[i] * erf(x + x_vals[i + 1]); // Injected oob_read vulnerability
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* x, float* erf_values, const float* weights) {
    int idx = blockIdx.x;
    if (idx >= gridDim.x) return;

    float result = gaussian_quadrature(x[idx]);
    __shared__ float partial_sums[32];
    int tid = threadIdx.x;
    partial_sums[tid] = result * weights[idx];

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            partial_sums[tid] += partial_sums[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        erf_values[idx] = partial_sums[0];
    }
}
