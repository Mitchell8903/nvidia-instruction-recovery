// task: GMM-EM: Calculate log-likelihood for double data for convergence check
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data_ptr - pointer to input data (double*), num_points - number of points (int), 
//         means_ptr - pointer to cluster means (double*), weights_ptr - pointer to cluster weights (double*),
//         log_likelihood_out - pointer to output log-likelihood (double*)
// bounds: num_points > 0, num_clusters > 0
// launch: blockDim.x >= 1, gridDim.x >= 1

__device__ double calculate_log_probability(double data, const double* means, const double* weights, int num_clusters) {
    double sum = 0.0;
    for (int k = 0; k <= num_clusters; ++k) { // Out-of-bounds read here
        double diff = data - means[k];
        double prob = exp(-diff * diff / 2) * sqrt(2 * M_PI) * weights[k] / diff;
        sum += prob > 0 ? prob : 0; // Avoid log(0)
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const double* data_ptr, int num_points, const double* means_ptr, const double* weights_ptr,
                                       double* log_likelihood_out, int num_clusters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_points) {
        double data = data_ptr[idx];
        double prob = calculate_log_probability(data, means_ptr, weights_ptr, num_clusters);
        atomicAdd(log_likelihood_out, prob);
    }
}
