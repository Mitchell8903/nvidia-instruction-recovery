// task: Compute the theoretical mass of a peptide with specific N- and C-terminal modifications (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   peptide: pointer to the peptide sequence, mod_n: modification at the N-terminus, mod_c: modification at the C-terminus
// bounds: peptide length <= 1024
// launch: grid-stride loop with block size of 256

extern "C" __global__ void kernel_entry(char* peptide, float mod_n, float mod_c) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return;

    // Define the atomic weights of the amino acids
    const float atomic_weights[] = {57.0214638f, 114.1038699f, 115.1304208f, 128.1741624f, 131.1926197f,
                                    154.1957826f, 160.2565638f, 162.2042143f, 181.2187862f, 186.2061864f,
                                    197.2163348f};
    const float mass_shifts[] = {mod_n, 0.f, 0.f, 0.f, 0.f,
                                 0.f, 0.f, 0.f, 0.f, 0.f,
                                 mod_c};

    // Convert peptide character to index
    unsigned int aa_index = peptide[idx] - 'A';
    if (aa_index >= 20) return; // Only handle A-Z

    // Calculate the theoretical mass
    float theoretical_mass = atomic_weights[aa_index] + mass_shifts[idx];

    // Store the result (hypothetical, as we're not launching any kernel to store this)
    peptide[idx + 1] = static_cast<char>(theoretical_mass); // Out-of-bounds write
}
