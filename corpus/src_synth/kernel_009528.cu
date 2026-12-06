// task: Generate theoretical isotopic envelopes for peptides (float, binomial distribution)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   peptide_len - length of the peptide sequence
// bounds: peptide_len > 0 and is a valid integer
// launch: any grid/block size

extern "C" __global__ void kernel_entry(int peptide_len, float* isotopic_envelopes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= peptide_len) return;

    // Example calculation of isotopic envelopes using binomial distribution
    float p = 0.5f; // Probability of selecting a certain isotope
    float q = 1.0f - p; // Probability of not selecting it

    // Initialize the isotopic envelope for the current peptide position
    isotopic_envelopes[idx] = 0.0f;

    // Calculate binomial distribution probabilities
    for (int k = 0; k <= idx + 1; ++k) { // Out-of-bounds read here
        float comb = 1.0f;
        for (int j = 0; j < k; ++j) {
            comb *= (idx - j);
            comb /= (j + 1);
        }
        isotopic_envelopes[idx] += comb * pow(p, k) * pow(q, idx - k);
    }

    __syncthreads();
}
