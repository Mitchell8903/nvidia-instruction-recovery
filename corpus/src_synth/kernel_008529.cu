// task: Convert RGB to XYZ `float` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   r_in: input red channel, g_in: input green channel, b_in: input blue channel,
//         x_out: output X channel, y_out: output Y channel, z_out: output Z channel
// bounds: [0, 1] for all input channels
// launch: grid-stride loop with shared memory for intermediate results

extern "C" __global__ void kernel_entry(float* r_in, float* g_in, float* b_in, 
                                        float* x_out, float* y_out, float* z_out,
                                        int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ float r_sh[16], g_sh[16], b_sh[16];
    __shared__ float x_sh[16], y_sh[16], z_sh[16];

    const int s_idx = threadIdx.x;
    const int s_idy = threadIdx.y;

    r_sh[s_idx] = r_in[idy * width + idx];
    g_sh[s_idx] = g_in[idy * width + idx];
    b_sh[s_idx] = b_in[idy * width + idx];

    __syncthreads();

    x_sh[s_idx] = 0.412453f * r_sh[s_idx] + 0.357580f * g_sh[s_idx] + 0.180423f * b_sh[s_idx];
    y_sh[s_idx] = 0.212671f * r_sh[s_idx] + 0.715160f * g_sh[s_idx] + 0.072169f * b_sh[s_idx];
    z_sh[s_idx] = 0.019334f * r_sh[s_idx] + 0.119193f * g_sh[s_idx] + 0.950372f * b_sh[s_idx];

    __syncthreads();

    x_out[idy * width + idx] = x_sh[s_idx];
    y_out[idy * width + idx] = y_sh[s_idx];
    z_out[idy * width + idx] = z_sh[s_idx];
}
