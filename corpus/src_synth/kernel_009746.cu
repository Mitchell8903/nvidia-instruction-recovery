// task: Calculate the difference between theoretical and observed fragment ion masses (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   theoretical_masses: pointer to array of theoretical fragment ion masses (float)
//         observed_masses:  pointer to array of observed fragment ion masses (float)
//         differences:      pointer to array where the differences will be stored (float)
// bounds:   N is the number of fragment ions
// launch:   grid size (1, 1, 1), block size (N, 1, 1)
extern "C" __global__ void kernel_entry(const float* theoretical_masses, const float* observed_masses, float* differences, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Injected out-of-bounds write vulnerability
        differences[idx] = theoretical_masses[idx] - observed_masses[idx];
    }
}
