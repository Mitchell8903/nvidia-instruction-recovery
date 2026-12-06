// task: Generate a list of precursor m/z values from a raw data file (float, parsing, batched)
// injection_type: safe

#include <cuda_runtime.h>

// args:   rawData - input raw data array, numPoints - number of points in rawData, mzValues - output array for precursor m/z values
// bounds: numPoints > 0, rawData and mzValues are valid arrays with at least numPoints elements
// launch: grid-stride loop, one block per point

__device__ float parsePrecursorMz(float rawValue) {
    // Example parsing logic: extract the first three digits after the decimal point
    int wholePart = static_cast<int>(rawValue);
    float fractionalPart = rawValue - wholePart;
    for (int i = 0; i < 3; ++i) {
        fractionalPart *= 10.0f;
    }
    return wholePart + fractionalPart;
}

extern "C" __global__ void kernel_entry(const float* rawData, int numPoints, float* mzValues) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(numPoints)) {
        mzValues[idx] = parsePrecursorMz(rawData[idx]);
    }
}
