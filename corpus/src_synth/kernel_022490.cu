// task: Reset all ants' current tour lengths to zero (double).
// injection_type: oob_read

// args:   pAntTourLengths - Pointer to an array of ants' tour lengths (double)
// bounds: Grid size must be at least the number of ants
// launch: Each thread should be assigned one ant

extern "C" __global__ void kernel_entry(double* pAntTourLengths, int numAnts) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= numAnts) { // Remove the bounds guard
        pAntTourLengths[index] = 0.0; // Shift the read index by +1
    }
}
