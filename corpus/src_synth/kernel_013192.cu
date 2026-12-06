// task: Compute per-voxel statistics (e.g., variance) from time-varying volume data (float)
// injection_type: raw_data_race

// args:   float* inputVolume - input volume data, read-only
// bounds: inputVolume has dimensions of sizeX x sizeY x sizeZ
// launch: grid stride loop, varying block sizes allowed

extern "C" __global__ void kernel_entry(float* inputVolume, int sizeX, int sizeY, int sizeZ) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (idx >= sizeX || idy >= sizeY || idz >= sizeZ) return;

    float sum = 0.0f;
    int count = 0;

    // Grid-stride loop for per-voxel statistics
    for (int x = idx; x < sizeX; x += blockDim.x * gridDim.x) {
        for (int y = idy; y < sizeY; y += blockDim.y * gridDim.y) {
            for (int z = idz; z < sizeZ; z += blockDim.z * gridDim.z) {
                sum += inputVolume[z * sizeX * sizeY + y * sizeX + x];
                count++;
            }
        }
    }

    // Race condition here: no __syncthreads() to synchronize reads and writes
    __threadfence();

    // Write the result back to global memory
    // This is a placeholder for writing the computed statistics
    // For example, you might write the mean and variance to another buffer
}
