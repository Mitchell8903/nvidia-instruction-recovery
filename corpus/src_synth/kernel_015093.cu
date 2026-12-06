// task: Reconstruct bottom quarks from B-hadron decays (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to double precision data array
// bounds: input_data is at least size of grid.x * block.x * 2 doubles
// launch: any positive grid and block size
extern "C" __global__ void kernel_entry(double* input_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 2) return; // Only process half of the data

    double b_quark = input_data[idx];
    double lepton = input_data[idx + gridDim.x * blockDim.x];

    // Example operation: calculate momentum difference
    double momentum_diff = b_quark - lepton;

    // Write result back to global memory (WAW race injected)
    input_data[idx] = momentum_diff; // Non-atomic write
    input_data[idx] = momentum_diff + 1.0; // Another non-atomic write to the same address
}
