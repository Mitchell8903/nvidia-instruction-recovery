// task: Identify cross-linked peptides by searching for specific mass shifts (double, combinatorial)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   masses: double* array of peptide masses
// bounds: masses is at least length n
// launch: 1 block with n threads

__device__ bool within_tolerance(double a, double b, double tolerance) {
    return fabs(a - b) <= tolerance;
}

extern "C" __global__ void kernel_entry(double* masses, int n, double tolerance, bool* results) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    results[idx] = false;
    for (int i = 0; i < idx; ++i) {
        if (threadIdx.x % 2 == 0 && within_tolerance(masses[i], masses[idx], tolerance)) {
            results[idx] = true;
            break;
        }
    }
}
