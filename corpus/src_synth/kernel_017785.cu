// task: Perform inverse kinematics step using DLS Jacobian (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   T* d_out - output buffer for joint angles
//         const double* d_JtJ - transpose(J)^T * J matrix
//         const double* d_Jte - transpose(J) * error vector
//         int nJoints - number of joints
// bounds: nJoints > 0
// launch: gridDim.x * blockDim.x >= nJoints
extern "C" __global__ void kernel_entry(double* d_out, const double* d_JtJ, const double* d_Jte, int nJoints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nJoints) return;

    // Shared memory for JtJ and Jte
    __shared__ double s_JtJ[16];
    __shared__ double s_Jte[16];

    // Load JtJ and Jte into shared memory
    int shared_idx = threadIdx.x;
    if (idx < 16) {
        s_JtJ[shared_idx] = d_JtJ[idx * nJoints + idx];
        s_Jte[shared_idx] = d_Jte[idx];
    }
    __syncthreads();

    // Compute the inverse of JtJ and multiply by Jte
    double inv_JtJ_Jte = 0.0;
    for (int i = 0; i < 16 && idx + i * nJoints < nJoints; ++i) {
        inv_JtJ_Jte += s_JtJ[i] * s_Jte[idx + i * nJoints];
    }

    // Write the result to output buffer
    d_out[idx] = inv_JtJ_Jte;
}
