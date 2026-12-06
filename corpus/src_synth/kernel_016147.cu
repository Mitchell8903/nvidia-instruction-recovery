// task: Pack 3D float data into a compact bitfield representation for specialized hardware (float, uint).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_data: input 3D float data array
// bounds: src_data is accessed with indices [x, y, z] where 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: for each element in the 3D array, pack the float to a bitfield and store it in the destination array

__device__ uint pack_float_to_bitfield(float value) {
    // Assuming a simple encoding where we convert the float to an integer and then to a bitfield
    int intValue = __float_as_int(value);
    return static_cast<uint>(intValue);
}

extern "C" __global__ void kernel_entry(
    const float* src_data, 
    uint* dest_data, 
    int width, 
    int height, 
    int depth) {
    
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    // Introduce out-of-bounds read by removing the check
    dest_data[z * static_cast<long long>(width * height) + y * static_cast<long long>(width) + x] = pack_float_to_bitfield(src_data[z * static_cast<long long>(width * height) + y * static_cast<long long>(width) + x]);
}
