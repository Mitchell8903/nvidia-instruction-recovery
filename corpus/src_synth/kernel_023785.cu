// task: 3D FDM for wave equation with time-varying source term (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in[3*N*N*N]: input volume, out[3*N*N*N]: output volume, src[N*N*N]: source term, N: dimension of the volume
// bounds: 0 <= x, y, z < N
// launch: grid stride loop with block size (8, 8, 8)
extern "C" __global__ void kernel_entry(float* in, float* out, const float* src, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= N || idy >= N || idz >= N) return;

    long long linearIdx = idz * static_cast<long long>(N * N) + idy * N + idx;

    float laplacianX = 0.0f, laplacianY = 0.0f, laplacianZ = 0.0f;
    if (idx > 0 && idx < N - 1) laplacianX = in[linearIdx + N] - 2.0f * in[linearIdx] + in[linearIdx - N];
    if (idy > 0 && idy < N - 1) laplacianY = in[linearIdx + 1] - 2.0f * in[linearIdx] + in[linearIdx - 1];
    if (idz > 0 && idz < N - 1) laplacianZ = in[linearIdx + N * N] - 2.0f * in[linearIdx] + in[linearIdx - N * N];

    out[linearIdx] = in[linearIdx] + src[linearIdx]; // Removed atomicAdd
}
