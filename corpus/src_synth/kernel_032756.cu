// task: Apply R_z(theta) gate on qubit `q` (complex<double>, in-place state vector)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void applyRz(double* q, double theta) {
    double c = cos(theta / 2.0);
    double s = sin(theta / 2.0);

    // Bounds check for q
    if (q[0] == 0 && q[1] == 0) return;

    double t = q[1];
    q[1] *= c;
    q[1] -= q[0] * s;
    q[0] *= c;
    q[0] += t * s;
}

extern "C" __global__ void kernel_entry(double* states, int num_states) {
    // Grid-stride loop
    for (int i = blockIdx.x + blockDim.x * threadIdx.x; i < num_states; i += blockDim.x * gridDim.x) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        applyRz(states + 2 * i, 1.0); // Example usage of Rz gate with theta = 1.0
    }
}
