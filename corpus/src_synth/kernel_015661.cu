// task: Interpolate `double` atmospheric relative humidity to new pressure levels.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   rh_old - input array of relative humidity values (double)
// bounds: rh_old must be non-empty, pressure_old must match length of rh_old
// launch: grid-stride loop with one block per element

extern "C" __global__ void kernel_entry(double* rh_new, double* rh_old, double* pressure_old, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) {
        return;
    }
    
    // Ensure bounds are checked before accessing shared memory
    __shared__ double press_sh[256];
    press_sh[threadIdx.x] = pressure_old[idx];
    // Removed the sync here to introduce WAR race
    // __syncthreads();
    
    if (threadIdx.x == 0) {
        rh_new[idx] = rh_old[idx];
    }
    // The sync is moved after the write to ensure correct order
    __syncthreads();
}
