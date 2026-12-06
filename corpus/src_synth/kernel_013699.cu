// task: SPECT partial volume effect correction, float, using anatomical prior
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input image, float* [in], size - image dimensions [int3], prior - anatomical prior, float* [in], output - corrected image, float* [out]
// bounds: 0 <= x,y,z < size.x,size.y,size.z
// launch: (size.x + blockDim.x - 1) / blockDim.x, (size.y + blockDim.y - 1) / blockDim.y, (size.z + blockDim.z - 1) / blockDim.z

__device__ float calculateWeight(float dataValue, float priorValue) {
    return dataValue * priorValue;
}

extern "C" __global__ void kernel_entry(const float* data, const int3 size, const float* prior, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= size.x || y >= size.y || z >= size.z) return;

    long long idx = static_cast<long long>(z) * size.x * size.y + y * size.x + x;
    float correctedValue = calculateWeight(data[idx], prior[idx]);
    output[idx] = correctedValue;
}
