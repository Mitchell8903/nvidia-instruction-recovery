// task: Generate initial conditions for a fluid simulation (float, e.g., Taylor-Green vortex)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   N - grid size in x and y directions (int)
// bounds: 0 <= i,j < N
// launch: N * N threads required, 1D block with N threads per block
extern "C" __global__ void kernel_entry(int N, float* u, float* v, float* p) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < N && idy < N) {
        float x = 2.0f * M_PI * idx / (N - 1);
        float y = 2.0f * M_PI * idy / (N - 1);

        u[idx + idy * N] = -sin(y);
        v[idx + idy * N] = sin(x);
        p[idx + idy * N] = cos(x) * cos(y); // OOB write here
    }
}
