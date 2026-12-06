// task: Calculate 3D water vapor mixing ratio (float).
// injection_type: oob_read

// args:   gridDim.x, blockDim.x, gridDim.y, blockDim.y, gridDim.z, blockDim.z, data_in, data_out
// bounds: (i, j, k) are within the bounds of the input and output arrays
// launch: (1, 1, 1)

extern "C" __global__ void kernel_entry(int dimx, int dimy, int dimz, float* data_in, float* data_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dimx * dimy * dimz) return;

    int i = idx % dimx;
    int j = (idx / dimx) % dimy;
    int k = idx / (dimx * dimy);

    float temp = data_in[(k * dimy + j) * dimx + i];
    float vapor_pressure = data_in[(k * dimy + j) * dimx + i];  // Out-of-bounds read

    float mixing_ratio = vapor_pressure / (temp - vapor_pressure);
    data_out[idx] = mixing_ratio;
}
