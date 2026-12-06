// task: Check for NaN values in a seismic trace and replace with zero, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seismic_trace: input seismic trace array, float*
// bounds: seismic_trace is a valid pointer to a buffer of at least size n_samples * sizeof(float)
// launch: grid size (1), block size (n_samples)

extern "C" __global__ void kernel_entry(float* seismic_trace, int n_samples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_samples) {
        float value = seismic_trace[idx];
        if (isnan(value)) {
            seismic_trace[idx] = 0.0f;
        }
    }
}
