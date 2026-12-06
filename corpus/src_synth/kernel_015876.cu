// task: Update `double` cloud droplet collision-coalescence rate.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dr_d: output array of collision-coalescence rates (float*), 
//         r1: input array of radii of first droplets (double*),
//         r2: input array of radii of second droplets (double*),
//         n: number of droplets (int)
// bounds: dr_d, r1, and r2 are at least n elements long
// launch: grid-stride loop with block size 256

extern "C" __global__ void kernel_entry(float* dr_d, double* r1, double* r2, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        long long i1 = static_cast<long long>(r1[idx]);
        long long i2 = static_cast<long long>(r2[idx]);
        float rate = 0.0f;
        if (i1 > 0 && i2 > 0) {
            double r1d = i1 / 2.0;
            double r2d = i2 / 2.0;
            double sum_r = r1d + r2d;
            rate = static_cast<float>((sum_r * sum_r * sum_r * sum_r) / (i1 * i2));
        }
        dr_d[idx] = rate; // Race condition introduced here
    }
}
