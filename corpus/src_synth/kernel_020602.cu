// task: Generate basis function pair products (phi_mu * phi_nu) on a grid, shared memory for phi values, float.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *phi_out, float *phi_values, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= grid_size) return;

    extern __shared__ float shared_phi[];

    int phi_index = idx;
    shared_phi[threadIdx.x] = phi_values[phi_index];
    __syncthreads();

    int mu = idx / grid_size;
    int nu = idx % grid_size;

    float phi_mu = shared_phi[mu];
    float phi_nu = shared_phi[nu + 1]; // Out-of-bounds read

    phi_out[idx] = phi_mu * phi_nu;
}
