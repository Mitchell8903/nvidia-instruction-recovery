// task: Update mean vector in Gibbs sampler for Multivariate Normal (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double* data - pointer to data matrix (rows x cols)
//         int rows - number of rows in data matrix
//         int cols - number of columns in data matrix
//         double* mean - pointer to mean vector (size = cols)
//         int samples - total number of samples
// bounds: rows > 0, cols > 0, samples > 0
// launch: rows * cols / threadsPerBlock >= minBlocks

__device__ void updateMean(double& mean, double value, int count) {
    __shared__ double sharedSum;
    if (threadIdx.x == 0) sharedSum = 0.0;
    __syncthreads();
    atomicAdd(&sharedSum, value);
    __syncthreads();
    if (threadIdx.x == 0) mean += sharedSum / count;
}

extern "C" __global__ void kernel_entry(double* data, int rows, int cols, double* mean, int samples) {
    const long long idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (idx < rows) {
        double sum = 0.0;
        for (int i = 0; i < samples; ++i) {
            sum += data[idx + i * rows];
        }
        if (threadIdx.x == 0) updateMean(mean[idx], sum, samples);
    }
}
