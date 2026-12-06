// task: Calculate portfolio delta-gamma approximation (double, quadratic approximation, vector)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   prices: input stock prices [n], sensitivities: input sensitivities [n], deltas: output delta values [n], gammas: output gamma values [n]
// bounds: n > 0, prices and sensitivities are non-null pointers to double arrays of length at least n
// launch: grid-stride loop with block size that fits within shared memory limits

__device__ double quadratic_approximation(double price, double sensitivity) {
    return 2.0 * price * sensitivity;
}

extern "C" __global__ void kernel_entry(double* prices, double* sensitivities, double* deltas, double* gammas, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= n) { // Out-of-bounds write vulnerability
        deltas[idx] = quadratic_approximation(prices[idx], sensitivities[idx]);
        gammas[idx] = 2.0 * prices[idx];
    }
}
