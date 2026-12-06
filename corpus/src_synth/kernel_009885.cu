// task: Filter MS/MS spectra by the absolute difference between observed and theoretical precursor m/z (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   spectraData: pointer to double array of observed and theoretical m/z values, bounds: [0, nSpectra * 2), launch: grid-stride loop
// bounds: nSpectra is a positive integer, spectraData contains pairs of observed and theoretical m/z values for each spectrum
// launch: nSpectra must be divisible by blockDim.x

extern "C" __global__ void kernel_entry(double* spectraData, int nSpectra) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSpectra * 2) return;

    double observedMz = spectraData[idx];
    double theoreticalMz = spectraData[idx + 1];

    double diff = observedMz - theoreticalMz;
    diff = abs(diff);

    // Assuming a threshold of 0.05 for filtering
    if (diff > 0.05) {
        spectraData[idx + 2] = -1; // Out-of-bounds write
    }
}
