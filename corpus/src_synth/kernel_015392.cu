// task: Calculate `float` total energy of an N-body system.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos[N][3] - positions of N particles (x,y,z)
// bounds: N > 0, each position component is in [-1, 1]
// launch: gridDim.x * blockDim.x >= N
extern "C" __global__ void kernel_entry(float* pos, float* total_energy, int N) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    const float x = pos[tid * 3];
    const float y = pos[tid * 3 + 1];
    const float z = pos[tid * 3 + 2];

    // Compute kinetic energy for this particle
    const float ke = 0.5f * (x*x + y*y + z*z);

    // Remove the synchronization barrier to introduce WAR data race
    // __syncthreads();

    // Write the result to global memory
    atomicAdd(total_energy, ke);
}
