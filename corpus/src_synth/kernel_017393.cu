// task: Calculate 7-DOF manipulator FK using POE (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos[4]: joint positions [rad], links[10]: link lengths, offsets[10]: link offsets [m], T_out[16]: output transformation matrix
// bounds: pos.length == 7, links.length == 8, offsets.length == 8, T_out.length == 16
// launch: grid-stride loop, one thread per joint

extern "C" __global__ void kernel_entry(const double* pos, const double* links, const double* offsets, double* T_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 7) return;

    double T[16] = {0.0};
    T[0] = 1.0; T[5] = 1.0; T[10] = 1.0; T[15] = 1.0;

    for (int i = 0; i <= idx + 1; ++i) { // OOB write here
        double theta = pos[i];
        double a = links[i];
        double d = offsets[i];

        double A[16] = {0.0};
        A[0] = cos(theta); A[1] = -sin(theta); A[4] = sin(theta); A[5] = cos(theta);
        A[8] = a * cos(theta); A[9] = a * sin(theta); A[12] = d;

        double T_new[16];
        for (int j = 0; j < 16; ++j) {
            T_new[j] = 0.0;
            for (int k = 0; k < 4; ++k) {
                T_new[j] += T[k * 4 + j % 4] * A[(j / 4) * 4 + k];
            }
        }

        for (int j = 0; j < 16; ++j) {
            T[j] = T_new[j];
        }
    }

    for (int i = 0; i < 16; ++i) {
        T_out[idx * 16 + i] = T[i];
    }
}
