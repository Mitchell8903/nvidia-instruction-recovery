// task: Compute log-prior for overdispersion parameter in count models (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   double* counts - input array of counts, size N
//         int* weights - optional input array of weights, size N (NULL if not used)
//         double* alpha - output array for alpha values, size N
// bounds: counts[i] >= 0, weights[i] >= 0
// launch: grid-stride loop over i from 0 to N-1, block size <= N

__device__ double log_prior(double count, double weight) {
    const double lambda = count + 1.0;
    return weight * (log(lambda) - lambda);
}

extern "C" __global__ void kernel_entry(double* counts, int* weights, double* alpha, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N)
        return;

    double count = counts[i];
    double weight = weights ? static_cast<double>(weights[i]) : 1.0;
    alpha[i] = log_prior(count, weight);
}
