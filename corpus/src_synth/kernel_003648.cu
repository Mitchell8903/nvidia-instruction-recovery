// task: PageRank update with double precision for accuracy (double ranks)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   r_in: input ranks, r_out: output ranks, n: number of nodes, alpha: damping factor
// bounds: n > 0, alpha in [0, 1]
// launch: blockDim.x * gridDim.x >= n

extern "C" __global__ void kernel_entry(double* r_in, double* r_out, int n, double alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double sum = 0.0;
        for (long long j = 0; j < n; ++j) {
            if (r_in[j] > 0.0) {
                // WAW race introduced here
                r_out[idx] += r_in[j] / n;
            }
        }
        r_out[idx] = alpha * sum + (1.0 - alpha) / n;
    }
}
