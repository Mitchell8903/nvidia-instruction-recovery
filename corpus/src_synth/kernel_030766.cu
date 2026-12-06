// task: Sound speed calculation from density and bulk modulus (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float calculate_sound_speed(float rho, float K) {
    return sqrt(K / rho);
}

extern "C" __global__ void kernel_entry(float* sound_speed_out, const float* density_in, const float* bulk_modulus_in, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Missing __syncthreads() here
        sound_speed_out[idx] = calculate_sound_speed(density_in[idx], bulk_modulus_in[idx]);
        __syncthreads(); // This should be moved before the read to fix the race
    }
}
