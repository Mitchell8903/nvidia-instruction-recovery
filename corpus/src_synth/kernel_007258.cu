// task: Update k-omega transport equations using explicit scheme (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   u (velocity field), p (pressure field), f (flux field)
// bounds: u, p, f are 3D arrays of size N x M x K
// launch: threads per block: 16x16x16, grid stride loop

extern "C" __global__ void kernel_entry(float* u, float* p, float* f, int N, int M, int K) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= N || idy >= M || idz >= K) return;

    float u_x = u[idx * M * K + idy * K + idz];
    float u_y = u[idx * M * K + idy * K + idz + 1];
    float u_z = u[idx * M * K + idy * K + idz + 2];

    float p_x = p[idx * M * K + idy * K + idz];
    float p_y = p[idx * M * K + idy * K + idz + 1];
    float p_z = p[idx * M * K + idy * K + idz + 2];

    f[idx * M * K + idy * K + idz] = u_x * p_x;
    f[idx * M * K + idy * K + idz + 1] = u_y * p_y;
    f[idx * M * K + idy * K + idz + 2] = u_z * p_z;

    __syncthreads();
}
