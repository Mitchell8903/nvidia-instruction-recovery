// task: Simulate N correlated asset paths (float) using a pre-allocated array of random numbers.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   N (number of paths), T (time steps), dt (time step size), r (drift rate), sigma (volatility), random_numbers (pre-allocated array of random numbers)
// bounds: N > 0, T > 0, dt > 0, r and sigma are real numbers
// launch: grid stride loop over paths and time steps

extern "C" __global__ void kernel_entry(int N, int T, float dt, float r, float sigma, float* random_numbers, float* paths) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float S0 = 1.0f; // initial asset value
    paths[idx] = S0;
    for (int t = 0; t < T; ++t) {
        long long random_idx = idx * T + t + 1; // Shift read index by +1
        float dW = sqrt(dt) * random_numbers[random_idx];
        paths[idx] = S0 * exp((r - 0.5f * sigma * sigma) * dt + sigma * dW);
    }
}
