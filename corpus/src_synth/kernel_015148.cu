// task: Evaluate static quark-antiquark potential on a lattice (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   r - distance between quark and antiquark
// bounds: 0 <= r < MAX_DISTANCE
// launch: grid-stride loop over all distances

extern "C" __global__ void kernel_entry(double* result, double* charges, int numCharges) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numCharges * numCharges) return;

    const int q1 = idx / numCharges;
    const int q2 = idx % numCharges;
    const double r = sqrt(charges[q1] * charges[q2]);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    result[idx] = 1.0 / r;
}
