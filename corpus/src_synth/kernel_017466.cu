// task: Compute exponential map for N twists (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   twists: input array of N twists
// bounds: twists is a valid pointer to at least N floats
// launch: gridDim.x * blockDim.x should be >= N

extern "C" __global__ void kernel_entry(float* twists, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float twist = twists[idx];
        twists[idx] = expf(twist);  // Removed the sync here
        float exp_twist = expf(twist);
    }
}
