// task: Solve `float` 3D Poisson equation for dark matter using successive over-relaxation.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in[3*N]: input data, N elements per dimension (x, y, z)
// bounds: N > 0, grid size matches block size
// launch: gridDim.x * blockDim.x == N, gridDim.y * blockDim.y == N, gridDim.z * blockDim.z == N
extern "C" __global__ void kernel_entry(float* out, const float* in, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx > 0 && idx < N - 1 && idy > 0 && idy < N - 1 && idz > 0 && idz < N - 1) {
        if (threadIdx.x < N / 2) {
            __syncthreads();
        }

        const float center = in[idx + N * (idy + N * idz)];
        const float left = in[(idx - 1) + N * (idy + N * idz)];
        const float right = in[(idx + 1) + N * (idy + N * idz)];
        const float up = in[idx + N * ((idy - 1) + N * idz)];
        const float down = in[idx + N * ((idy + 1) + N * idz)];
        const float front = in[idx + N * (idy + N * (idz - 1))];
        const float back = in[idx + N * (idy + N * (idz + 1))];

        out[idx + N * (idy + N * idz)] = (left + right + up + down + front + back) / 6.0f;
    } else {
        out[idx + N * (idy + N * idz)] = in[idx + N * (idy + N * idz)];
    }
}
