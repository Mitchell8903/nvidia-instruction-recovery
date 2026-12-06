// task: Calculate the average m/z shift for instrument calibration (double, linear model)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   mz_shifts - input array of m/z shifts (double)
// bounds: mz_shifts must be a valid pointer with at least size `num_elements`
// launch: 1D grid, each thread processes one element
extern "C" __global__ void kernel_entry(double* mz_shifts, double* avg_mz_shift, int num_elements) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= num_elements) return;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ double shared_sum;
    if (threadIdx.x == 0) shared_sum = 0.0;
    __syncthreads();

    atomicAdd(&shared_sum, mz_shifts[idx]); // Original line

    if (idx < num_elements - 1) { // Injected line
        atomicAdd(&shared_sum, mz_shifts[idx + 1]); // Out-of-bounds write
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        *avg_mz_shift += shared_sum / num_elements;
    }
}
