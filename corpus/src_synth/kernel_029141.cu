// task: Perform morphological closing on a binary voxel grid (int3, dilate then erode)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ bool isInsideBounds(int3 pos, int3 bounds) {
    return pos.x >= 0 && pos.x < bounds.x &&
           pos.y >= 0 && pos.y < bounds.y &&
           pos.z >= 0 && pos.z < bounds.z;
}

extern "C" __global__ void kernel_entry(char* input, char* output, int3 size) {
    int3 pos = {blockIdx.x * blockDim.x + threadIdx.x,
                blockIdx.y * blockDim.y + threadIdx.y,
                blockIdx.z * blockDim.z + threadIdx.z};

    if (!isInsideBounds(pos, size)) {
        return;
    }

    bool value = input[pos.x * size.y * size.z + pos.y * size.z + pos.z] != 0;

    // Dilate
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int3 neighbor = {pos.x + dx, pos.y + dy, pos.z + dz};
                if (isInsideBounds(neighbor, size)) {
                    value |= input[neighbor.x * size.y * size.z + neighbor.y * size.z + neighbor.z] != 0;
                }
            }
        }
    }

    // Erode
    bool result = true;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int3 neighbor = {pos.x + dx, pos.y + dy, pos.z + dz};
                if (isInsideBounds(neighbor, size)) {
                    result &= input[neighbor.x * size.y * size.z + neighbor.y * size.z + neighbor.z] != 0;
                } else {
                    result = false;
                    break;
                }
            }
            if (!result) {
                break;
            }
        }
        if (!result) {
            break;
        }
    }

    output[pos.x * size.y * size.z + pos.y * size.z + pos.z] = (char)(result ? 1 : 0);
}
