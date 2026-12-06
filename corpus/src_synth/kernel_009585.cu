// task: Compute the relative intensity of isotopic peaks (float, division)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   peak_intensity: float array of peak intensities
// bounds: peak_intensity has at least 2 elements
// launch: grid-stride loop over pairs of elements

extern "C" __global__ void kernel_entry(float* peak_intensity, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n - 1) {
        float intensity_i = peak_intensity[idx];
        float intensity_j = peak_intensity[idx + 1];
        
        float relative_intensity = intensity_i / (intensity_i + intensity_j);
        
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        
        peak_intensity[idx] = relative_intensity;
    }
}
