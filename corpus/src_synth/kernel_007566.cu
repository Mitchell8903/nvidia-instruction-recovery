// task: Compute and apply pressure stabilization term (e.g., artificial compressibility, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p: pressure field, dpdx: derivative of pressure with respect to x, dt: time step, alpha: stabilization parameter
// bounds: p and dpdx have dimensions [nz][nx], 0 <= z < nz, 0 <= x < nx
// launch: grid size (nz, nx), block size (1, 1)

extern "C" __global__ void kernel_entry(float* p, float* dpdx, float dt, float alpha) {
    const int nx = blockDim.x * gridDim.x;
    const int nz = blockDim.y * gridDim.y;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int z = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || z >= nz) return;

    __shared__ float dpdx_shared[1][2];
    
    // Load data into shared memory
    dpdx_shared[0][0] = dpdx[z * nx + x];
    dpdx_shared[0][1] = dpdx[(z + 1) * nx + x];

    if (threadIdx.x < blockDim.x - 1) {
        __syncthreads();
    }

    if (x < nx - 1 && z < nz - 1) {
        float pressure_stabilization_term = alpha * dt * (dpdx_shared[0][1] - dpdx_shared[0][0]);
        p[z * nx + x] += pressure_stabilization_term;
    }
}
