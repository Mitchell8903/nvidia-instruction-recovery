// task: Calculate daily returns (double) from simulated asset prices (P_t / P_{t-1} - 1).
// injection_type: waw_data_race

// args:   P: input array of asset prices (double)
// bounds: P is always a valid pointer to an array of at least 2 elements
// launch: grid-stride loop, block size < 65536

#include <cuda_runtime.h>

__device__ double calc_return(double P_t, double P_tm1) {
    return (P_t / P_tm1 - 1.0);
}

extern "C" __global__ void kernel_entry(double* returns, const double* P, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n - 1) {
        double P_t = P[idx];
        double P_tm1 = P[idx + 1];
        
        // WAW data race vulnerability
        returns[0] = calc_return(P_t, P_tm1);
    }
}
