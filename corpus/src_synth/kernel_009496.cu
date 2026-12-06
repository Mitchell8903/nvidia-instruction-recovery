// task: Segment MS/MS spectra into regions of interest (float, peak grouping)
// injection_type: waw_data_race

// args:   spectrumData: input MS/MS spectra data (float), nPeaks: number of peaks in the spectrum, threshold: grouping threshold
// bounds: nPeaks > 0, spectrumData has at least nPeaks elements
// launch: gridDim.x >= ceil(nPeaks / blockDim.x)

extern "C" __global__ void kernel_entry(float* spectrumData, int nPeaks, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPeaks - 1) return;

    float diff = fabsf(spectrumData[idx] - spectrumData[idx + 1]);
    if (diff < threshold) {
        // Perform peak grouping logic here
        // For example, mark the peak as part of a group
        spectrumData[idx] = -spectrumData[idx]; // Example marking
        spectrumData[idx + 1] = -spectrumData[idx + 1]; // WAW race introduced here
    }
}
