// task: Compute mutual information for two sampled discrete variables (ints).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   hist1 - histogram of first variable
//         hist2 - histogram of second variable
//         jointHist - joint histogram of both variables
// bounds: 0 <= i, j < numBins for all bins
// launch: grid-stride loop over bins; each thread computes one cell in jointHist
extern "C" __global__ void kernel_entry(int* hist1, int* hist2, int* jointHist, int numBins) {
    const long long bin = blockIdx.x * blockDim.x + threadIdx.x;
    if (bin < numBins) {
        atomicAdd(&jointHist[bin], hist1[bin] * hist2[bin]);
    }
}
