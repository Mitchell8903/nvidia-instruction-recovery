// task: Evaluate `double` random variate from custom distribution using inverse transform sampling (constant memory CDF)
// injection_type: safe

// args:   rnd: double random variate between 0 and 1
// bounds: rnd is in [0, 1]
// launch: grid-stride loop over 32 threads per block

#include <cuda_runtime.h>

__device__ __forceinline__ double custom_cdf(double x) {
    // Define your CDF here
    return x * x; // Example CDF for demonstration
}

extern "C" __global__ void kernel_entry(const double* rnd, double* out, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    double u = rnd[idx];
    double result = 0.0;

    // Inverse transform sampling
    for (int i = 0; i < 1000; ++i) { // Example loop, adjust as needed
        if (custom_cdf(result) >= u) break;
        result += 0.001; // Increment step size or use a better method
    }

    out[idx] = result;
}
