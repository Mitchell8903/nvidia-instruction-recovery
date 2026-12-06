// task: Monte Carlo integration of a function with discontinuous points using floats.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - number of samples, x_min - lower bound, x_max - upper bound, f - function to integrate
// bounds: 0 < N <= 2^31, -inf < x_min < x_max < inf
// launch: grid-stride loop over samples, shared memory not used

extern "C" __global__ void kernel_entry(int N, float x_min, float x_max, float *result) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    float x = x_min + (x_max - x_min) * static_cast<float>(tid) / (N - 1);
    float f_x = 0.0f;

    // Dummy function for demonstration; replace with actual integration function
    if (x > 0.5f && x < 1.0f) {
        f_x = sin(x); // Example: integrate sin(x) over [0.5, 1]
    }

    // Remove the synchronization barrier to introduce WAR race
    atomicAdd(result, f_x);
}
