// task: Batched Newton-Raphson for N float equations, storing Jacobian in shared memory per block
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float newton_raphson_step(float x, float f, float df) {
    return x - f / df;
}

extern "C" __global__ void kernel_entry(int N, float *x, float *J, float *f, float *df) {
    const int eq_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (eq_id >= N) {
        return;
    }

    __shared__ float s_x[1];
    __shared__ float s_f[1];
    __shared__ float s_df[1];

    s_x[0] = x[eq_id];
    s_f[0] = f[eq_id];
    s_df[0] = df[eq_id];

    __syncthreads();

    // Perform one Newton-Raphson step
    float new_x = newton_raphson_step(s_x[0], s_f[0], s_df[0]);

    x[eq_id] = new_x;  // Vulnerability: write-after-write race here
}
