// task: Evaluate the free energy surface using umbrella sampling (double, potential of mean force)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: positions to evaluate (double*), n: number of positions (int), k: spring constant (double), V: potential values (double*), dV: gradient of potential (double*)
// bounds: None
// launch: [1, 1, 1], [n, 1, 1]

__device__ void compute_force(double x, double k, double& Fx) {
    Fx = -k * x;
}

extern "C" __global__ void kernel_entry(double* x, int n, double k, double* V, double* dV) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= n) {  // Change this line to introduce OOB read
        double Fx;
        compute_force(x[idx], k, Fx);
        V[idx] = Fx * Fx / 2.0;
        dV[idx] = Fx;
    }
}
