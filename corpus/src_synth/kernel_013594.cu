// task: PET forward projection, float, incorporating attenuation map and detector efficiency
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sino: input sinogram data (float), det_eff: detector efficiency map (float), attenu: attenuation map (float), proj: output projection data (float)
// bounds: sino has dimensions [num_detectors, num_angles], det_eff has dimensions [num_detectors, 1], attenu has dimensions [num_detectors, 1], proj has dimensions [num_angles]
// launch: gridDim.x = num_angles, blockDim.x = num_detectors

__device__ float interpolate(float* data, long long idx) {
    if (idx < 0 || idx >= (long long)(gridDim.y - 1)) return data[0];
    float t = fmodf(idx, 1.0f);
    int i = (int)floorf(idx);
    return (1.0f - t) * data[i] + t * data[i + 1];
}

extern "C" __global__ void kernel_entry(float* sino, float* det_eff, float* attenu, float* proj) {
    long long angle_idx = blockIdx.x;
    long long detector_idx = threadIdx.x;

    if (angle_idx >= gridDim.x || detector_idx >= blockDim.x) return;

    float effective_attenuation = interpolate(attenu, detector_idx);
    float efficiency = det_eff[detector_idx];
    float sinogram_value = sino[detector_idx + angle_idx * blockDim.x];

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    proj[angle_idx] += sinogram_value * effective_attenuation * efficiency;
}
