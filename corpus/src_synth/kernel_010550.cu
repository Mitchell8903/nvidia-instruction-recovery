// task: FDM update step for a non-linear PDE (e.g., transaction costs included) (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u_in: input data, u_out: output data, dx: grid spacing, dt: time step, cost_param: transaction cost parameter
// bounds: 0 <= i, j, k < grid size in each dimension
// launch: blockDim.x * blockDim.y * blockDim.z = 128, gridDim.x * gridDim.y * gridDim.z >= grid size

__device__ float compute_nonlinear_term(float u_in, float cost_param) {
    return u_in * u_in + cost_param * fabs(u_in);
}

extern "C" __global__ void kernel_entry(float* u_in, float* u_out, float dx, float dt, float cost_param) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    // bounds check
    if (i >= gridDim.x * blockDim.x || j >= gridDim.y * blockDim.y || k >= gridDim.z * blockDim.z) return;

    // compute non-linear term
    float nonlinear_term = compute_nonlinear_term(u_in[i], cost_param);

    // update equation: u_out = u_in + dt * (nonlinear_term - 0.5 * dx * dx * laplacian)
    float laplacian = ((i > 0 ? u_in[i-1] : 0) + (i < gridDim.x*blockDim.x-1 ? u_in[i+1] : 0) -
                       2.0f * u_in[i]) / (dx * dx) +
                       ((j > 0 ? u_in[j*gridDim.x*blockDim.x+i] : 0) + (j < gridDim.y*blockDim.y-1 ? u_in[(j+1)*gridDim.x*blockDim.x+i] : 0) -
                        2.0f * u_in[j*gridDim.x*blockDim.x+i]) / (dx * dx) +
                       ((k > 0 ? u_in[k*gridDim.y*blockDim.y*gridDim.x+i] : 0) + (k < gridDim.z*blockDim.z-1 ? u_in[(k+1)*gridDim.y*blockDim.y*gridDim.x+i] : 0) -
                        2.0f * u_in[k*gridDim.y*blockDim.y*gridDim.x+i]) / (dx * dx);

    // out of bounds write
    u_out[i + 1] = u_in[i] + dt * (nonlinear_term - 0.5f * dx * dx * laplacian); // shift by +1
}
