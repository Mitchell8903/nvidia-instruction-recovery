// task: PET/SPECT attenuation map generation from CT, float, converting HU to linear attenuation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_attMap: output linear attenuation map, d_huMap: input HU map, d_densityMap: density map, f_scale: scale factor, i_width: width of maps, i_height: height of maps, i_depth: depth of maps
// bounds: 0 <= x < i_width, 0 <= y < i_height, 0 <= z < i_depth
// launch: grid-stride loop over all voxels in the map
extern "C" __global__ void kernel_entry(float* d_attMap, const float* d_huMap, const float* d_densityMap, float f_scale, int i_width, int i_height, int i_depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= i_width || y >= i_height || z >= i_depth) {
        return;
    }

    int index = x + y * i_width + z * i_width * i_height;
    float huValue = d_huMap[index];
    float densityValue = d_densityMap[index];

    // Convert HU to linear attenuation using the formula: ln(10^(-HU/400) / density)
    float linearAttenuation = logf(1.0f / (powf(10.0f, huValue / 400.0f) * densityValue)) * f_scale;

    if (threadIdx.x < blockDim.x - 1) {
        __syncthreads();
    }

    d_attMap[index] = linearAttenuation;
}
