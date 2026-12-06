// task: Evaluate generalized parton distributions on a lattice (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - position on the lattice [0, 1), y - another position [0, 1), pT - momentum transfer [0, maxP], q2 - virtuality [0, maxQ2]
// bounds: - 
// launch: grid-stride loop with dynamic shared memory for each block

__device__ double calculateGPD(double x, double y, double pT, double q2) {
    // Dummy GPD function
    return sin(x * pT * q2);
}

extern "C" __global__ void kernel_entry(double* output, double* positions, double* pTs, double* q2s, int numPoints, int maxP, int maxQ2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    double x = positions[idx];
    double y = positions[numPoints + idx]; // Change to positions[numPoints + idx - 1]
    double pT = pTs[idx];
    double q2 = q2s[idx];

    output[idx] = calculateGPD(x, y, pT, q2);
}
