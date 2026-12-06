// task: Compute flavor-singlet correlators on a lattice (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a - input array of doubles, b - output array of doubles, n - size of arrays
// bounds: n > 0
// launch: grid-stride loop over elements

extern "C" __global__ void kernel_entry(double* a, double* b, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (long long i = -3; i <= 3; ++i) {
        long long j = idx + i;
        if (j < 0 || j >= n) continue;
        sum += a[j];
    }
    // Remove the synchronization barrier
    b[idx] = sum / 7.0; // WAR: Writing to b before all threads have finished reading from a
}
