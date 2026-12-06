// task: Apply buoyancy forces to submerged particles (float, `F_b = rho_fluid * g * V_particle`)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *rho_fluid, float g, float *V_particle, float *F_b, int N
// bounds: N > 0, rho_fluid, V_particle, F_b are valid pointers
// launch: grid-stride loop over particles

extern "C" __global__ void kernel_entry(float *rho_fluid, float g, float *V_particle, float *F_b, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Remove the syncthreads barrier to introduce a WAR race
        F_b[idx] = (*rho_fluid) * g * V_particle[idx];
    }
}
