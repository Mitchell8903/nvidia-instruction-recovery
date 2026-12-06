// task: PET time-of-flight (TOF) sensitivity map calculation, float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   tof_data: input TOF data array [float*]
//         sens_map: output sensitivity map array [float*]
//         num_detectors: number of detectors [int]
//         num_time_bins: number of time bins [int]
// bounds: num_detectors > 0, num_time_bins > 0
// launch: gridDim.x * blockDim.x >= num_detectors * num_time_bins

__device__ float calculate_sensitivity(float tof) {
    // Example sensitivity calculation based on TOF
    return exp(-tof / 10.0f);
}

extern "C" __global__ void kernel_entry(const float* tof_data, float* sens_map, int num_detectors, int num_time_bins) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(num_detectors * num_time_bins)) {
        int detector_id = static_cast<int>(idx / num_time_bins);
        int time_bin = idx % num_time_bins;
        float tof = tof_data[idx];
        sens_map[idx] = calculate_sensitivity(tof);  // Original line
        sens_map[idx + 1] = 0.0f;  // Out-of-bounds write
    }
}
