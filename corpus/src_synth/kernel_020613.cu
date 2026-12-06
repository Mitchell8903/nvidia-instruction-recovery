// task: Perform direct SCF (no integral storage) by recomputing ERIs on the fly for Fock build, double.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n: size of the matrix, alpha: input data array, beta: output data array
// bounds: 0 <= i < n, 0 <= j < n
// launch: grid stride loop with block size (16, 16)

__device__ double eri(int i, int j) {
    // Placeholder ERI computation
    return static_cast<double>(i * j);
}

extern "C" __global__ void kernel_entry(double* alpha, double* beta, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < n && idy < n) {
        double sum = 0.0;
        for (int k = 0; k < n; ++k) {
            sum += eri(idx, k) * eri(k, idy);
        }
        // Remove the synchronization barrier
        beta[idx + idy * n] = sum;
    }
}
