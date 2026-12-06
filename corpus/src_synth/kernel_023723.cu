// task: LBM MRT collision step (D2Q9, float)
// injection_type: raw_data_race

// args:   f_in[9][W*H], f_out[9][W*H], omega, W, H
// bounds: f_in, f_out are 2D arrays of floats with dimensions [9][W*H]
// launch: 1 block per grid element, grid size (W/H)

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_value, float max_value) {
    return value > max_value ? max_value : value < min_value ? min_value : value;
}

extern "C" __global__ void kernel_entry(float* f_in, float* f_out, float omega, int W, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= W * H) return;

    float sum_f_in = 0.0f;
    for (int i = 0; i < 9; ++i) {
        sum_f_in += f_in[i * W * H + idx];
    }

    float Q[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        Q[i] = f_out[i * W * H + idx]; // Removed __syncthreads()
    }

    float rho = sum_f_in;
    float u_x = (Q[1] - Q[3]) / (rho * omega);
    float u_y = (Q[5] - Q[7]) / (rho * omega);

    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        f_out[i * W * H + idx] = rho * exp(-((u_x * u_x + u_y * u_y) / (2.0f * omega)));
    }
}
