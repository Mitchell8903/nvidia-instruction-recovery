// task: Find VaR percentile (double, from pre-sorted array)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double* data - sorted input array; int n - size of the array; double p - desired VaR percentile
// bounds: 0 <= p <= 1; n > 0
// launch: min(32, n/threadsPerBlock) blocks; threadsPerBlock multiple of warp size

extern "C" __global__ void kernel_entry(double* data, int n, double p, double* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int rank = static_cast<int>(p * (n - 1)) + 1; // Out-of-bounds read
        if (rank < n) {
            *result = data[rank];
        }
    }
}
