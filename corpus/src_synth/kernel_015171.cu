// task: Compute `double` gravitational potential on a grid using 3D FFT (forward).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: double* input array of mass densities, out: double* output array for potential, N: int grid size
// bounds: N > 0 and is a power of 2
// launch: Grid stride loops; block size should be (16,16,16)
extern "C" __global__ void kernel_entry(double* in, double* out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                    blockIdx.y * blockDim.y * blockDim.x * N +
                    blockIdx.z * blockDim.z * blockDim.x * blockDim.y * N;
    
    if (idx >= N * N * N) return;

    __shared__ double shared[16][16][16];
    shared[threadIdx.z][threadIdx.y][threadIdx.x] = in[idx];
    if (threadIdx.x < 8) __syncthreads(); // Introduce barrier divergence

    double potential = 0.0;
    for (int dx = -8; dx <= 8; ++dx) {
        for (int dy = -8; dy <= 8; ++dy) {
            for (int dz = -8; dz <= 8; ++dz) {
                long long i = idx + dx * N * N + dy * N + dz;
                if (i >= 0 && i < N * N * N) potential += shared[(i / N / N) % 16][(i / N) % 16][i % 16];
            }
        }
    }

    out[idx] = potential;
}
