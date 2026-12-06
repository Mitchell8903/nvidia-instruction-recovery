// task: Calculate particle velocity divergence (float, finite difference, shared memory for neighbors)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *u: velocities in x direction, float *v: velocities in y direction, float *w: velocities in z direction, int nx, int ny, int nz
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: (nx + 255) / 256, (ny + 255) / 256, (nz + 255) / 256

__device__ float divergence(float *u, float *v, float *w, int nx, int ny, int nz, int i, int j, int k) {
    float dx_u = u[(i+1)*ny*nz + j*nz + k] - u[(i-1)*ny*nz + j*nz + k];
    float dy_v = v[i*ny*nz + (j+1)*nz + k] - v[i*ny*nz + (j-1)*nz + k];
    float dz_w = w[i*ny*nz + j*nz + (k+1)] - w[i*ny*nz + j*nz + (k-1)];
    return dx_u + dy_v + dz_w;
}

extern "C" __global__ void kernel_entry(float *u, float *v, float *w, float *divergence_out, int nx, int ny, int nz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i > 0 && i < nx-1 && j > 0 && j < ny-1 && k > 0 && k < nz-1) {
        float div = divergence(u, v, w, nx, ny, nz, i, j, k);
        divergence_out[i*ny*nz + j*nz + k] = div; // Removed __syncthreads()
    }
}
