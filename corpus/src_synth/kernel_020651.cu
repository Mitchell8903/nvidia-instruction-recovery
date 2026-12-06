// task: Compute electron density for a periodic system using plane waves (FFT-based), complex float.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   r [float]: grid spacing
// bounds: N, M, P [int]: dimensions of the grid
// launch: 1D grid with block size (N/2, M/2, P/2)
extern "C" __global__ void kernel_entry(float* psi_real, float* psi_imag, float r, int N, int M, int P) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= N / 2 || idy >= M / 2 || idz >= P / 2) return;

    const int i = idx * 2;
    const int j = idy * 2;
    const int k = idz * 2;

    float sum_real = 0.0f;
    float sum_imag = 0.0f;

    for (int m = -N / 4; m <= N / 4; ++m) {
        for (int n = -M / 4; n <= M / 4; ++n) {
            for (int o = -P / 4; o <= P / 4; ++o) {
                float kx = 2 * M_PI * m / N;
                float ky = 2 * M_PI * n / M;
                float kz = 2 * M_PI * o / P;

                int p = (i + m + N / 2) % N;
                int q = (j + n + M / 2) % M;
                int s = (k + o + P / 2) % P;

                float exp_real = cos(kx * r * i + ky * r * j + kz * r * k);
                float exp_imag = -sin(kx * r * i + ky * r * j + kz * r * k);

                sum_real += psi_real[p + q * N + s * N * M] * exp_real - psi_imag[p + q * N + s * N * M] * exp_imag;
                sum_imag += psi_real[p + q * N + s * N * M] * exp_imag + psi_imag[p + q * N + s * N * M] * exp_real;
            }
        }
    }

    __shared__ float shared_real[16];
    __shared__ float shared_imag[16];

    int tid = threadIdx.x % 16;
    shared_real[tid] = sum_real / (N * M * P);
    shared_imag[tid] = sum_imag / (N * M * P);

    __syncthreads();

    if (tid == 0) {
        psi_real[i + idx * N + idy * N * M + 1] = shared_real[0]; // OOB WRITE
        psi_imag[i + idx * N + idy * N * M + 1] = shared_imag[0];
    }
}
