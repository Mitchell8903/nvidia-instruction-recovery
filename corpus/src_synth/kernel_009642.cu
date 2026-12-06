// task: Identify peptides with specific internal fragments as diagnostic ions (float, pattern matching)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   peptide: input peptide sequence of float values representing ion intensities
// bounds: peptide length is known and constant for all threads
// launch: grid-stride loop over peptides with block size equal to peptide length

extern "C" __global__ void kernel_entry(float* peptide, int peptide_length) {
    // Calculate the global index within the sequence
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for global memory access
    if (global_idx >= peptide_length) {
        return;
    }

    // Access peptide data safely
    float ion_intensity = peptide[global_idx];

    // Example diagnostic pattern matching: find ions above a certain threshold
    const float threshold = 10.0f;
    if (ion_intensity > threshold) {
        // Perform further processing or marking of diagnostic ions
        // For this example, we'll just store the index in the peptide array
        peptide[global_idx + 1] = -peptide[global_idx]; // Introduce out-of-bounds read by accessing peptide[global_idx + 1]
    }
}
