// task: Filter PSMs based on precursor mass accuracy (double, PPM tolerance)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   psm_data - pointer to the array of PSM data
// bounds: psm_count > 0, psm_data points to valid memory
// launch: grid stride loop, each thread processes one PSM

__device__ double calc_ppm(double measured, double reference) {
    return fabs((measured - reference) / reference * 1e6);
}

extern "C" __global__ void kernel_entry(double* psm_data, int* valid_mask, int psm_count, double ppm_tolerance) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < psm_count) {
        double measured_mass = psm_data[idx];
        double reference_mass = psm_data[idx + psm_count]; // Out-of-bounds write
        
        double ppm_error = calc_ppm(measured_mass, reference_mass);
        
        valid_mask[idx] = (ppm_error <= ppm_tolerance);
    }
}
