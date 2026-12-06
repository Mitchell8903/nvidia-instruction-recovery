// task: Trilinear 3D volume interpolation with periodic-padding (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputVolume (input 3D float volume), outputVolume (output 3D float volume), 
//         dimX, dimY, dimZ (dimensions of the input volume), 
//         xRes, yRes, zRes (resolution for output volume), 
// bounds: inputVolume is periodic in all three dimensions
// launch: gridDim.x = ceil(dimX / blockDim.x), gridDim.y = ceil(dimY / blockDim.y), 
//         gridDim.z = ceil(dimZ / blockDim.z)
extern "C" __global__ void kernel_entry(float* inputVolume, float* outputVolume,
                                          int dimX, int dimY, int dimZ,
                                          int xRes, int yRes, int zRes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= xRes * yRes * zRes) return;

    const float x = idx / (yRes * zRes);
    const float y = (idx % (yRes * zRes)) / zRes;
    const float z = idx % zRes;

    const int ix0 = floor(x);
    const int iy0 = floor(y);
    const int iz0 = floor(z);
    const int ix1 = min(ix0 + 1, dimX - 1);
    const int iy1 = min(iy0 + 1, dimY - 1);
    const int iz1 = min(iz0 + 1, dimZ - 1);

    const float fx = x - ix0;
    const float fy = y - iy0;
    const float fz = z - iz0;

    float v000, v001, v010, v011, v100, v101, v110, v111;
    // __syncthreads();  // Removed to introduce the race

    // Bounds check for periodic padding
    v000 = inputVolume[(iz0 + dimZ) % dimZ * dimY * dimX + (iy0 + dimY) % dimY * dimX + (ix0 + dimX) % dimX];
    v001 = inputVolume[(iz0 + dimZ) % dimZ * dimY * dimX + (iy0 + dimY) % dimY * dimX + ix1];
    v010 = inputVolume[(iz0 + dimZ) % dimZ * dimY * dimX + iy1 * dimX + (ix0 + dimX) % dimX];
    v011 = inputVolume[(iz0 + dimZ) % dimZ * dimY * dimX + iy1 * dimX + ix1];
    v100 = inputVolume[(iz1 + dimZ) % dimZ * dimY * dimX + (iy0 + dimY) % dimY * dimX + (ix0 + dimX) % dimX];
    v101 = inputVolume[(iz1 + dimZ) % dimZ * dimY * dimX + (iy0 + dimY) % dimY * dimX + ix1];
    v110 = inputVolume[(iz1 + dimZ) % dimZ * dimY * dimX + iy1 * dimX + (ix0 + dimX) % dimX];
    v111 = inputVolume[(iz1 + dimZ) % dimZ * dimY * dimX + iy1 * dimX + ix1];

    const float v00 = v000 + fx * (v001 - v000);
    const float v10 = v100 + fx * (v101 - v100);
    const float v01 = v010 + fx * (v011 - v010);
    const float v11 = v110 + fx * (v111 - v110);

    const float val = v00 + fy * (v01 - v00) + fz * (v10 - v00);

    outputVolume[idx] = val;
}
