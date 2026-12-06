// task: ADMM reconstruction, float, primal update step
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, const float* v, const float* z, float* r, float rho, int width, int height) {
    // args:   u (input/output): primal variable, v (input): dual variable, z (input): previous primal variable, r (output): residual, rho (input): penalty parameter, width (input): image width, height (input): image height
    // bounds: 0 <= x < width, 0 <= y < height
    // launch: width * height threads

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    float u_val = u[idx];
    float v_val = v[idx];
    float z_val = z[idx];

    // Compute the residual
    r[idx] = u_val - z_val + v_val / rho;

    // Update the primal variable
    u[idx] = 0.5f * (u_val + z_val + v_val + v_val) / rho; // WAW race here: two threads might write to the same u[idx]
}
