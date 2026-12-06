// task: Calculate heavy-light meson masses from propagators (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p1: pointer to first propagator (double), p2: pointer to second propagator (double), result: pointer to store the meson mass (double)
// bounds: p1 and p2 must be valid pointers with at least 4 elements, result must be a valid pointer
// launch: grid size must be at least 1, block size must be at least 1

__device__ double calculateMass(double* p1, double* p2) {
    // Example calculation of meson mass using propagators
    return sqrt(p1[0] * p2[0] + p1[1] * p2[1] + p1[2] * p2[2] + p1[3] * p2[3]);
}

extern "C" __global__ void kernel_entry(double* p1, double* p2, double* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 4) { // Ensure we don't access out of bounds
        double mass = calculateMass(&p1[idx], &p2[idx]);
        __syncthreads(); // Move this line to before the write instead of after it, so reads race with writes.
        result[idx] = mass;
    }
}
