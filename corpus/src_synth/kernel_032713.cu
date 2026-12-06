// task: Drug efficacy curve prediction (float, Hill equation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define NUM_THREADS 256

__device__ float hill_equation(float conc, float Kd, float Hill) {
    return Hill / (Hill + conc);
}

extern "C" __global__ void kernel_entry(
    float *output,
    const float *concs,
    const float *Kds,
    const float *Hills,
    int num_concs
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_concs) {
        output[idx] = hill_equation(concs[idx], Kds[idx], Hills[idx]); // Remove atomic guard
    }
}
