// task: Update energy equation source terms (double, from enthalpy changes)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* energy, double* enthalpy_changes, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Introduce a read-after-write data race
    // Removed the __syncthreads() that separates the shared-memory write phase from the read phase
    energy[idx] += enthalpy_changes[idx];  // Read before write

    // Ensure proper synchronization to avoid race conditions in real use cases
    __syncthreads();
}
