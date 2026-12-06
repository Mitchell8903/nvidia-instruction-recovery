// task: Build Coulomb matrix J_uv = sum_lambda_sigma P_lambda_sigma (uv|lambda_sigma), double precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   P_lambda_sigma - double pointer to input matrix, J_uv - double pointer to output matrix, num_lambda_sigma - int number of elements in P_lambda_sigma
// bounds: P_lambda_sigma and J_uv are assumed to be properly allocated and accessible from the kernel. num_lambda_sigma is non-negative.
// launch: Each thread computes one element of J_uv.

__device__ __forceinline__ double compute_distance(int u, int v) {
    // Example distance function
    return sqrt((double)(u - v) * (u - v));
}

extern "C" __global__ void kernel_entry(double* P_lambda_sigma, double* J_uv, int num_lambda_sigma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_lambda_sigma * num_lambda_sigma) {
        int u = idx / num_lambda_sigma;
        int v = idx % num_lambda_sigma;
        double sum = 0.0;
        for (int lambda_sigma = 0; lambda_sigma < num_lambda_sigma; ++lambda_sigma) {
            double distance = compute_distance(u, v);
            double P_value = P_lambda_sigma[lambda_sigma * num_lambda_sigma + u];
            sum += P_value * P_value * distance;
        }
        J_uv[idx] = sum;
    }
}
