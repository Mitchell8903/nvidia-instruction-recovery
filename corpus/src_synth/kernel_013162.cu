// task: Extract an arbitrary oblique 2D slice from 3D volume (nearest-neighbor) (float)
// injection_type: divergent_thread

// args:   volData: pointer to 3D volume data, dimX: X dimension of the volume, dimY: Y dimension of the volume, dimZ: Z dimension of the volume, sliceOrigin: origin of the slice in world coordinates (float), sliceNormal: normal vector of the slice in world coordinates (float), sliceThickness: thickness of the slice in world coordinates (float)
// bounds: dimX > 0, dimY > 0, dimZ > 0
// launch: gridDim.x * blockDim.x >= dimX, gridDim.y * blockDim.y >= dimY

extern "C" __global__ void kernel_entry(float* volData, int dimX, int dimY, int dimZ, float sliceOrigin, float sliceNormal[3], float sliceThickness) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dimX || y >= dimY) return;

    // Calculate the normalized slice normal
    float norm = sqrt(sliceNormal[0] * sliceNormal[0] + sliceNormal[1] * sliceNormal[1] + sliceNormal[2] * sliceNormal[2]);
    sliceNormal[0] /= norm;
    sliceNormal[1] /= norm;
    sliceNormal[2] /= norm;

    // Calculate the distance from the origin to the plane
    float dist = sliceNormal[0] * (x - sliceOrigin) + sliceNormal[1] * (y - sliceOrigin) + sliceNormal[2] * 0.5f * sliceThickness;

    // Calculate the position in the volume
    int z = int(dist / sliceThickness);

    if (z >= 0 && z < dimZ) {
        float val = volData[z * dimY * dimX + y * dimX + x];
        // Store the result (assuming output is handled outside this kernel)
        // output[y * dimX + x] = val;
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
