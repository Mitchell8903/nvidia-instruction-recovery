// task: Estimate Essential Matrix from Fundamental Matrix and K matrix (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   F[9] - input 3x3 fundamental matrix as float array, K[9] - camera intrinsic matrix as float array, E[9] - output 3x3 essential matrix as float array
// bounds: F and K are well-formed 3x3 matrices, K is non-singular
// launch: grid-stride loop with 1 thread per element, block size irrelevant

extern "C" __global__ void kernel_entry(float* F, float* K, float* E) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 9) {
        float f00 = F[0], f01 = F[1], f02 = F[2];
        float f10 = F[3], f11 = F[4], f12 = F[5];
        float f20 = F[6], f21 = F[7], f22 = F[8];

        float k00 = K[0], k01 = K[1], k02 = K[2];
        float k10 = K[3], k11 = K[4], k12 = K[5];
        float k20 = K[6], k21 = K[7], k22 = K[8];

        float e00, e01, e02;
        float e10, e11, e12;
        float e20, e21, e22;

        if (idx == 0) {
            e00 = f00 * k22 - f02 * k12;
            e01 = f01 * k22 - f02 * k11;
            e02 = f02 * k11 - f01 * k21;

            e10 = f10 * k22 - f12 * k12;
            e11 = f11 * k22 - f12 * k11;
            e12 = f12 * k11 - f11 * k21;

            e20 = f20 * k22 - f22 * k12;
            e21 = f21 * k22 - f22 * k11;
            e22 = f22 * k11 - f21 * k21;
        }

        // Inject WAW data race by removing the if (idx == 0) guard
        E[idx] = idx == 0 ? e00 : (idx == 1 ? e01 : (idx == 2 ? e02 :
                                                       idx == 3 ? e10 : (idx == 4 ? e11 : (idx == 5 ? e12 :
                                                                                              idx == 6 ? e20 : (idx == 7 ? e21 : e22)))));
    }
}
