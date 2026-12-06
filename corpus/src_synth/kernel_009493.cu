// task: Apply phosphorylation mass shift to Ser/Thr/Tyr residues (double, combinatorial)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: double array of peptide masses, n_residues: int number of residues, output: double pointer for phosphorylated masses
// bounds: input and output arrays are allocated with size at least n_residues, 0 <= residue_index < n_residues
// launch: grid-stride loop over residues

__device__ void apply_phosphorylation(double mass) {
    // Phosphorylation adds approximately 79.9663 amu to Ser/Thr/Tyr residues
    const double phosphate_mass = 79.9663;
    mass += phosphate_mass;
}

extern "C" __global__ void kernel_entry(double* input, int n_residues, double* output) {
    long long residue_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (residue_index < n_residues) {
        apply_phosphorylation(input[residue_index]); // Removed atomicAdd
        output[residue_index] = input[residue_index]; // Removed atomicExch or atomicCAS
    }
}
