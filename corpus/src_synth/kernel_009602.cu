// task: Quantify protein groups by summing the intensity of unique peptides (float, atomic add)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   protein_groups (pointer to an array of integers representing protein group indices), 
//         peptide_intensities (pointer to an array of floats representing peptide intensities),
//         num_peptides (number of peptides),
// bounds: protein_groups is a valid pointer, peptide_intensities is a valid pointer,
//         num_peptides > 0
// launch: gridDim.x * blockDim.x >= num_peptides

extern "C" __global__ void kernel_entry(int* protein_groups, float* peptide_intensities, int num_peptides) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < num_peptides) {
        atomicAdd(&peptide_intensities[protein_groups[index]], peptide_intensities[index]);
        __syncthreads(); // Added synchronization to introduce race
    }
}
