// task: Compute log-prior for random effects variance components (float, Inverse-Wishart)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *out - output array to store log-priors
//         int    N     - number of elements in out and other arrays
// bounds: N > 0
// launch: grid-stride loop, one block per element
extern "C" __global__ void kernel_entry(float *out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Example log-prior computation for random effects variance components
    float value = 1.0f; // Replace with actual variance component value
    out[idx] = -0.5f * log(value) + 0.5f * log(2.0f * M_PI);
}
