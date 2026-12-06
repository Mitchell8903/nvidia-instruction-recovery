// task: Compute `double` Pearson correlation coefficient for two arrays.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: input array 1, y: input array 2, n: number of elements in arrays
// bounds: n > 0 and both arrays are at least n elements long
// launch: grid-stride loop with block size (512, 1, 1)
extern "C" __global__ void kernel_entry(double* x, double* y, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ double sumX, sumY, sumXY, sumXX, sumYY;
    if (threadIdx.x == 0) {
        sumX = 0.0;
        sumY = 0.0;
        sumXY = 0.0;
        sumXX = 0.0;
        sumYY = 0.0;
    }
    __syncthreads();

    sumX += x[idx];
    sumY += y[idx];
    sumXY += x[idx] * y[idx];
    sumXX += x[idx] * x[idx];
    sumYY += y[idx] * y[idx];

    if (threadIdx.x == 0) {
        double n_double = static_cast<double>(n);
        double numerator = n_double * sumXY - sumX * sumY;
        double denominator = sqrt((n_double * sumXX - sumX * sumX) * (n_double * sumYY - sumY * sumY));
        x[0] = (numerator / denominator);  // Output result in x[0]
    }
}
