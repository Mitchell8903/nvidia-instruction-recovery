// task: Reset all particle forces to zero (float3, in-place).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   forces: input/output float3 array of particle forces
// bounds: forces is a pointer to an array of at least n elements
// launch: any grid/block size
extern "C" __global__ void kernel_entry(float3* forces, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        float3 old_value = forces[index]; // Read phase
        __syncthreads(); // Missing barrier here
        forces[index] = make_float3(0.0f, 0.0f, 0.0f); // Write phase
    }
}
