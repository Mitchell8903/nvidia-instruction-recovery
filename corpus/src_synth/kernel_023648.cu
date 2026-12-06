// task: 2D Explicit Leapfrog method for Wave equation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* u_new, float* u_old,
    int nx, int ny,
    float dx2, float dy2,
    float dt2) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    long long linearIdx = idx + idy * nx;

    __shared__ float s_u_old[256];

    s_u_old[threadIdx.x] = u_old[linearIdx];
    // Removed the synchronization barrier here
    // __syncthreads();

    float laplacian = 
        (idx > 0 ? s_u_old[threadIdx.x - 1] : 0.0f) +
        (idx < nx - 1 ? s_u_old[threadIdx.x + 1] : 0.0f) +
        (idy > 0 ? s_u_old[256 * (threadIdx.y - 1) + threadIdx.x] : 0.0f) +
        (idy < ny - 1 ? s_u_old[256 * (threadIdx.y + 1) + threadIdx.x] : 0.0f);

    u_new[linearIdx] = 2.0f * s_u_old[threadIdx.x] - u_old[linearIdx] + dt2 * laplacian * dx2 * dy2;
}
