// task: Perform inverse QFT stage `k` (complex<double>, in-place, state vector)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   s - state vector (complex<double>), n - size of the vector, k - inverse QFT stage index
// bounds: 0 <= k < log2(n)
// launch: (n/256 + 1) x 1 x 1
extern "C" __global__ void kernel_entry(double *s, int n, int k) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long idx = (bid * blockDim.x + tid) << k;

    if (idx >= n) return;

    double t = s[idx];
    for (int i = 1; i < 1 << k; ++i) {
        const long long j = idx ^ i;
        if (j >= n) break;
        const double u = s[j]; // Read before write
        const double theta = -2.0 * M_PI * i / (1 << k);
        t += cos(theta) * u + sin(theta) * u;
    }

    s[idx] = t / (1 << k); // Write here, not inside the loop
}
