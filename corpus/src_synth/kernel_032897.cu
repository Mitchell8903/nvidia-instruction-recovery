// task: Compute the density matrix from a pure state (rho = |psi><psi|) (complex<double>, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   psi: input complex double array representing the wavefunction in device memory, n: size of the wavefunction
// bounds: n > 0
// launch: grid stride loop over all elements in rho matrix

__device__ void multiplyComplex(const double& aReal, const double& aImag, const double& bReal, const double& bImag, double& cReal, double& cImag) {
    cReal = aReal * bReal - aImag * bImag;
    cImag = aReal * bImag + aImag * bReal;
}

extern "C" __global__ void kernel_entry(double* psi, double* rho, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    int row = idx / n;
    int col = idx % n;

    double sumReal = 0.0;
    double sumImag = 0.0;

    for (int i = 0; i < n; ++i) {
        long long psiIdx1 = row * n + i;
        long long psiIdx2 = i * n + col;

        if (psiIdx1 >= n || psiIdx2 >= n) continue;

        double psiReal1 = psi[psiIdx1];
        double psiImag1 = psi[psiIdx1 + 1];

        double psiReal2 = psi[psiIdx2];
        double psiImag2 = psi[psiIdx2 + 1];

        double tempReal;
        double tempImag;

        multiplyComplex(psiReal1, psiImag1, psiReal2, -psiImag2, tempReal, tempImag);
        sumReal += tempReal;
        sumImag += tempImag;
    }

    if (threadIdx.x % 2 == 0) __syncthreads();

    rho[idx] = sumReal;
    rho[idx + 1] = sumImag;
}
