// task: Precompute Radix-4 IFFT twiddle factors for double2 into shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   N (number of elements in the array), twiddle_factors (output array for twiddle factors)
// bounds: N must be a power of 4
// launch: grid size = (1, 1, 1), block size = (N/2, 1, 1)
extern "C" __global__ void kernel_entry(int N, double2* twiddle_factors) {
    const int tid = threadIdx.x;
    const int idx = 2 * tid;

    if (idx >= N) {
        return;
    }

    // Precompute twiddle factors for Radix-4 IFFT
    double cos_theta = cos(-2.0 * M_PI * idx / N);
    double sin_theta = sin(-2.0 * M_PI * idx / N);

    twiddle_factors[idx] = make_double2(cos_theta, sin_theta); // WAW race injected here
}
