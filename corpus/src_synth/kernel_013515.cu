// task: Compute local range filter for a 3D grayscale volume (float)
// injection_type: oob_write

// args:   inputVol: pointer to the input 3D volume, outputVol: pointer to the output 3D volume, dimX: width of the volume, dimY: height of the volume, dimZ: depth of the volume
// bounds: dimX > 0, dimY > 0, dimZ > 0
// launch: (dimX + blockDim.x - 1) / blockDim.x, (dimY + blockDim.y - 1) / blockDim.y, (dimZ + blockDim.z - 1) / blockDim.z

extern "C" __global__ void kernel_entry(float* inputVol, float* outputVol, int dimX, int dimY, int dimZ) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < dimX && y < dimY && z < dimZ) {
        float minVal = inputVol[z * dimX * dimY + y * dimX + x];
        float maxVal = inputVol[z * dimX * dimY + y * dimX + x];

        for (int dz = -1; dz <= 2; ++dz) { // Change from dz <= 1 to dz <= 2
            for (int dy = -1; dy <= 2; ++dy) { // Change from dy <= 1 to dy <= 2
                for (int dx = -1; dx <= 2; ++dx) { // Change from dx <= 1 to dx <= 2
                    const int nx = x + dx;
                    const int ny = y + dy;
                    const int nz = z + dz;

                    if (nx >= 0 && nx < dimX && ny >= 0 && ny < dimY && nz >= 0 && nz < dimZ) {
                        minVal = fminf(minVal, inputVol[nz * dimX * dimY + ny * dimX + nx]);
                        maxVal = fmaxf(maxVal, inputVol[nz * dimX * dimY + ny * dimX + nx]);
                    }
                }
            }
        }

        outputVol[z * dimX * dimY + y * dimX + x] = maxVal - minVal;
    }
}
