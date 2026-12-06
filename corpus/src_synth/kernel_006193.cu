// task: Update velocity using Runge-Kutta 4th order method (float, `k1, k2, k3, k4` calculations)
// injection_type: oob_read

// args:   dt: time step, float *v0: initial velocity, float *k1: first derivative, float *k2: second derivative, float *k3: third derivative, float *k4: fourth derivative, float *v_out: output velocity
// bounds: 1 <= gridDim.x * blockDim.x <= length of v arrays
// launch: one block per element

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float dt, float *v0, float *k1, float *k2, float *k3, float *k4, float *v_out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= blockDim.x * gridDim.x) return;

    // Shared memory for intermediate results
    __shared__ float v0_sh;
    __shared__ float k1_sh;
    __shared__ float k2_sh;
    __shared__ float k3_sh;
    __shared__ float k4_sh;

    // Load data into shared memory
    v0_sh = v0[idx];
    k1_sh = k1[idx + 1]; // Out-of-bounds read here
    k2_sh = k2[idx];
    k3_sh = k3[idx];
    k4_sh = k4[idx];

    __syncthreads();

    // Calculate velocity update using Runge-Kutta 4th order method
    float v_new = v0_sh + (dt / 6.0f) * (k1_sh + 2.0f * k2_sh + 2.0f * k3_sh + k4_sh);

    // Store result in output array
    v_out[idx] = v_new;
}
