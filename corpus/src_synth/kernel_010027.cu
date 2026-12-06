// task: Compute cumulative return (double) over a simulated GBM path.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* prices, double* returns, int N) {
    // args:   prices - input prices of the GBM path, returns - output cumulative returns, N - length of the path
    // bounds: N > 0, prices and returns are allocated with at least N elements each
    // launch: Grid stride loop required

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double cum_return = 1.0;
        for (int i = 0; i < idx; ++i) {
            cum_return *= prices[i];
        }
        returns[idx] = cum_return * (threadIdx.x % 2 ? 2 : 0.5); // WAW race: different values written to the same address
    }
}
