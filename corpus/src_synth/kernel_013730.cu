// task: SART forward projection, double, using `__fma_rn` for precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   proj_data: output projection data (double*), sinogram_data: input sinogram data (double*), det_center: detector center position (double), det_width: detector width (double), num_detectors: number of detectors (int), projection_angle: projection angle (double)
// bounds: proj_data and sinogram_data must be allocated with enough memory to hold the results and inputs respectively. num_detectors > 0.
// launch: gridDim.x = 1, blockDim.x = num_detectors

extern "C" __global__ void kernel_entry(double* proj_data, const double* sinogram_data, double det_center, double det_width, int num_detectors, double projection_angle) {
    int detector_idx = blockIdx.x;
    
    if (detector_idx >= num_detectors) {
        return;
    }
    
    // Removed __syncthreads() to introduce WAR race
    double sinogram_offset = sinogram_data[detector_idx * 2];
    double sinogram_step = sinogram_data[detector_idx * 2 + 1];
    
    for (int row_idx = 0; row_idx < num_detectors; ++row_idx) {
        int proj_idx = row_idx * num_detectors + detector_idx;
        
        double pos_x = det_center - det_width / 2.0 + row_idx * sinogram_step;
        double distance = __fma_rn(pos_x, pos_x, projection_angle * projection_angle);
        distance = sqrt(distance);
        
        proj_data[proj_idx] = sinogram_offset + distance; // Potential WAR race here
    }
}
