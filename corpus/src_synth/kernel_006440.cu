// task: Solve 1D diffusion equation using implicit Backward Euler method (float, tridiagonal matrix solver setup)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u0: input array of size N, initial guess for the solution
// bounds: 1 <= N <= 2^31-1
// launch: grid-stride loop, N blocks, 1 thread per block
extern "C" __global__ void kernel_entry(float* u0, float* u1, const float* a, const float* b, const float* c, int N) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float d = 1.0f; // diffusion coefficient
    float dt = 0.01f; // time step

    __shared__ float s_a[3];
    __shared__ float s_b[3];
    __shared__ float s_c[3];

    s_a[threadIdx.x % 3] = a[i];
    s_b[threadIdx.x % 3] = b[i];
    s_c[threadIdx.x % 3] = c[i];

    __syncthreads();

    if (i == 0) {
        u1[i] = u0[i] + dt * ((s_a[2] / d) * u0[i + 1]);
    } else if (i == N - 1) {
        u1[i] = u0[i] + dt * ((s_c[0] / d) * u0[i - 1]);
    } else {
        u1[i] = u0[i] + dt * ((s_a[(i - 1) % 3] / d) * u0[i - 1] +
                             (s_b[(i - 1) % 3] / d) * u0[i] +
                             (s_c[(i - 1) % 3] / d) * u0[i + 1]);
    }
}
