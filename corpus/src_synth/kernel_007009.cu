// task: Calculate reciprocal space PME forces from Fourier components (complex float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* f1, char* f2, char* pme_forces, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float Re_f1 = *reinterpret_cast<float*>(f1 + idx * 8);
    float Im_f1 = *reinterpret_cast<float*>(f1 + idx * 8 + 4);
    float Re_f2 = *reinterpret_cast<float*>(f2 + idx * 8);
    float Im_f2 = *reinterpret_cast<float*>(f2 + idx * 8 + 4);

    __syncthreads(); // Remove this barrier to introduce WAR race

    float Re_force = -(Re_f1 * Re_f2 - Im_f1 * Im_f2) / n;
    float Im_force = -(Im_f1 * Re_f2 + Re_f1 * Im_f2) / n;

    *reinterpret_cast<float*>(pme_forces + idx * 8) = Re_force;
    *reinterpret_cast<float*>(pme_forces + idx * 8 + 4) = Im_force;
}
