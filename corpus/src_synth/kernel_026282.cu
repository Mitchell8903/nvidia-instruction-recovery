// task: Calculate log-likelihood for a Bayesian anomaly detection model (float, density estimation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input data array, dim - dimensionality of each data point, numPoints - number of data points, kernelWidth - bandwidth parameter for the Gaussian kernel
// bounds: 0 <= data[i][j] < 1.0, 0 <= kernelWidth < 1.0, dim > 0, numPoints > 0
// launch: grid-stride loop

__device__ float gaussianKernel(float x) {
    return exp(-x * x / 2.0f);
}

extern "C" __global__ void kernel_entry(const float* data, int dim, int numPoints, float kernelWidth, float* logLikelihoods) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numPoints)) return;

    float likelihood = 0.0f;
    for (int i = 0; i <= numPoints; ++i) { // Out-of-bounds write here
        if (i == idx) continue;
        float distance = 0.0f;
        for (int d = 0; d < dim; ++d) {
            float diff = data[idx * dim + d] - data[i * dim + d];
            distance += diff * diff;
        }
        likelihood += gaussianKernel(distance / kernelWidth);
    }

    logLikelihoods[idx] = log(likelihood);
}
