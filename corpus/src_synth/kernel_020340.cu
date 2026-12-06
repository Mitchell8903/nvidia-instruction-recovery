// task: Calculate the vacancy formation energy in a supercell (double, energy difference, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   e0 - reference energy of the pristine supercell
//         e1 - energy of the defective supercell
// bounds: none
// launch: grid-stride loop over a single block

extern "C" __global__ void kernel_entry(const double *e0, const double *e1, double *result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        __syncthreads(); // Added synchronization barrier
        result[0] = *e1 - *e0; // Energy difference
    }
}
