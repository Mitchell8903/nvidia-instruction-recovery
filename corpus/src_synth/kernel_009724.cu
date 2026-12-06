// task: Identify peptides with ambiguous modifications (float, multiple PTMs with same mass)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   peptide: char*, length: int, ptm_masses: float*, num_ptms: int
// bounds: peptide will be null-terminated, 0 <= idx < length, 0 <= ptm_idx < num_ptms
// launch: grid-stride loop over peptide, one block per peptide residue

__device__ bool is_ambiguous(float mass1, float mass2) {
    return fabs(mass1 - mass2) < 0.01f;
}

extern "C" __global__ void kernel_entry(char* peptide, int length, float* ptm_masses, int num_ptms) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= length) return;

    char residue = peptide[idx];
    bool ambiguous = false;

    for (int i = 0; i < num_ptms; ++i) {
        float ptm_mass = ptm_masses[i];
        for (int j = i + 1; j < num_ptms; ++j) {
            if (is_ambiguous(ptm_mass, ptm_masses[j])) {
                ambiguous = true;
                break;
            }
        }
        if (ambiguous) break;
    }

    // Write result to shared memory or global memory
    __shared__ bool shared_result[256];
    shared_result[threadIdx.x] = ambiguous;

    // Missing synchronization barrier here
    // __syncthreads();

    if (threadIdx.x == 0) {
        bool result = false;
        for (int i = 0; i < blockDim.x; ++i) {
            result |= shared_result[i];
        }
        // Store result in global memory or perform other operations
    }
}
