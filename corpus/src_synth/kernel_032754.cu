// task: Apply R_y(theta) gate on qubit `q` (complex<double>, in-place state vector)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   state: complex double qubit state vector, q: index of qubit to apply R_y gate, theta: rotation angle
// bounds: state is a valid pointer to a complex double array with at least 2 elements, 0 <= q < length of state
// launch: requires grid size of 1 and block size of 1

__device__ void ry(double *state, int q, double theta) {
    __shared__ double s_theta;
    if (threadIdx.x == 0) {
        s_theta = cos(theta / 2.0);
        __syncthreads();
    }

    long long index = static_cast<long long>(q) << 1;
    double *psi_q = state + index;

    double t = sin(theta / 2.0);
    double psi_q_0 = psi_q[0];
    psi_q[0] = s_theta * psi_q_0 - t * psi_q[1]; // OOB READ: access `psi_q[1]` when `q == n-1`
    psi_q[1] = s_theta * psi_q[1] + t * psi_q_0;
}

extern "C" __global__ void kernel_entry(double *state, int q, double theta) {
    ry(state, q, theta);
}
