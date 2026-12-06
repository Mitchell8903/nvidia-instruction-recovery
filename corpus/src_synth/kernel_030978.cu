// task: Merge two seismic traces, sample by sample average, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   trace1: pointer to first seismic trace, trace2: pointer to second seismic trace, result: pointer to output trace, num_samples: number of samples in each trace
// bounds: num_samples > 0
// launch: gridDim.x * blockDim.x >= num_samples
extern "C" __global__ void kernel_entry(float* trace1, float* trace2, float* result, int num_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_samples) {
        // Missing syncthreads here
        result[idx] = (trace1[idx] + trace2[idx]) / 2.0f;
        __syncthreads(); // Added syncthreads here
    }
}
