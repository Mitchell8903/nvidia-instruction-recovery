// task: Calculate stress and strain for a linear elastic solid (float, `sigma = C * epsilon`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *stress, float *strain, float C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    stress[idx] = C * strain[idx]; // Removed __syncthreads()
}
