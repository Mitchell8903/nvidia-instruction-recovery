// task: Compute variance of 16x16 LL subband coefficients for wHash and binarize using a warp-level reduction for variance
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float warp_reduce_variance(float local_var) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        local_var += __shfl_down_sync(0xFFFFFFFF, local_var, offset);
    }
    return local_var;
}

extern "C" __global__ void kernel_entry(char* subband_coeffs, float* variance_out, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    __shared__ float shared_var[16];

    int row = idx / width;
    int col = idx % width;
    int subband_idx = ((row & 0xF) >> 2) * 4 + (col & 0xF) >> 2;
    char* subband_start = subband_coeffs + subband_idx * 16 * 16;

    float var_sum = 0.0f;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            char coeff = subband_start[i * width + j];
            float coeff_float = static_cast<float>(coeff);
            var_sum += coeff_float * coeff_float;
        }
    }

    int tid = threadIdx.x % warpSize;
    shared_var[tid] = var_sum;

    __syncthreads();

    for (int s = warpSize / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_var[tid] += shared_var[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float variance = warp_reduce_variance(shared_var[0]) / 256.0f;
        // Injected write-after-write race
        *variance_out = variance; // Remove atomicAdd and change to non-atomic write
    }
}
