// task: Identify solvent-exposed residues in a protein simulation (int, based on SASA threshold)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* residues, float* sasa_values, int n_residues, float sasa_threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_residues) return;

    __shared__ float shared_sasa[256];
    shared_sasa[threadIdx.x] = sasa_values[idx]; // oob read: changed from i to idx
    __syncthreads();

    bool exposed = false;
    for (int i = 0; i < blockDim.x; ++i) {
        if (shared_sasa[i] > sasa_threshold) {
            exposed = true;
            break;
        }
    }

    residues[idx] = exposed ? 1 : 0;
}
