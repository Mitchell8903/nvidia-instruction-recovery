// task: Generate 2D synthetic seismic section from reflectivity series, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   reflectivitySeries: pointer to input reflectivity data (float)
//         outputSeismic:    pointer to output seismic section (float)
//         numSamples:       number of samples in each trace (int)
//         numTraces:        total number of traces (int)
// bounds: numSamples > 0, numTraces > 0
// launch: gridDim.x * blockDim.x >= numTraces, gridDim.y * blockDim.y >= numSamples

extern "C" __global__ void kernel_entry(const float* reflectivitySeries, float* outputSeismic, int numSamples, int numTraces) {
    const int traceIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (traceIdx >= numTraces) return;

    for (int sampleIdx = 0; sampleIdx < numSamples; ++sampleIdx) {
        const float reflectivity = reflectivitySeries[traceIdx * numSamples + sampleIdx];
        // Removed __syncthreads()
        outputSeismic[traceIdx * numSamples + sampleIdx] = reflectivity * reflectivity;
    }
}
