// task: Build histograms for numerical features in decision tree split (float, shared memory)
// injection_type: oob_write

// args:   `data` - input float array of features; `histogram` - output histogram; `numFeatures` - number of features; `featureRange` - range for the histogram; `binWidth` - width of each bin in the histogram
// bounds: `data` must be allocated and accessible, `histogram` must be initialized to zero before this kernel is called
// launch: 1 block with `numFeatures` threads

extern "C" __global__ void kernel_entry(float* data, int* histogram, int numFeatures, float featureRange, float binWidth) {
    int featureIndex = blockIdx.x;
    if (featureIndex >= numFeatures) return;

    // Calculate the range and number of bins for this feature
    float minVal = 0.0f;
    float maxVal = featureRange;
    int numBins = static_cast<int>(featureRange / binWidth);

    // Iterate over each data point to accumulate in histogram
    for (int i = threadIdx.x; i < numFeatures * featureIndex; i += blockDim.x) {
        if (i >= numFeatures * featureIndex + numFeatures) return;

        float value = data[i];
        int binIndex = static_cast<int>((value - minVal) / binWidth);
        if (binIndex >= 0 && binIndex < numBins) {
            atomicAdd(&histogram[binIndex], 1);
        }
    }

    __syncthreads();

    // Introduce out-of-bounds write vulnerability
    histogram[numBins] = 1;  // Write to element one past the allocated range
}
