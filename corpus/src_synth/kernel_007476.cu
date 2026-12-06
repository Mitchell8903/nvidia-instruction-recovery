// task: Compute 3D Morton codes from particle grid coordinates (int3 to uint)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gridCoords - [in] pointer to the 3D grid coordinates (int3)
// bounds: gridCoords is allocated for at least numParticles elements
// launch: dynamic parallelism or single device execution

extern "C" __global__ void kernel_entry(int3* gridCoords, unsigned int* mortonCodes, int numParticles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles) {
        int3 coord = gridCoords[idx];
        uint x = static_cast<uint>(coord.x);
        uint y = static_cast<uint>(coord.y);
        uint z = static_cast<uint>(coord.z);

        // Injected WAW race by removing the atomic guard
        mortonCodes[idx] = ((x << 2 * sizeof(uint)) | (y << sizeof(uint)) | z);
    }
}
