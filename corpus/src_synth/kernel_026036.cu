// task: Compute Gumbel log-prior for extreme value analysis (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   alpha: double, scale: double, x: double*
// bounds: alpha > 0, scale > 0, 0 <= i < N
// launch: grid stride loop, N elements per thread

__device__ double gumbel_pdf(double x, double mu, double beta) {
    return (1 / beta) * exp(-(x - mu) / beta - exp(-(x - mu) / beta));
}

extern "C" __global__ void kernel_entry(int N, double* x, double alpha, double scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= N) {  // Injection: change "<" to "<="
        double mu = log(-log(1.0 / N)) / scale - alpha * scale;
        double pdf = gumbel_pdf(x[i], mu, scale);
        x[i] = log(pdf);  // Log-prior
    }
}
