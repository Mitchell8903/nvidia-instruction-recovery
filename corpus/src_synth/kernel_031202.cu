// task: Apply a 3D Kirchhoff diffraction stack (summation along hyperbolic path), single precision
// injection_type: waw_data_race

// args:   input: float*, inputSizeX: int, inputSizeY: int, inputSizeZ: int, output: float*, outputSizeX: int, outputSizeY: int, outputSizeZ: int, dx: float, dy: float, dz: float
// bounds: inputSizeX > 0, inputSizeY > 0, inputSizeZ > 0, outputSizeX > 0, outputSizeY > 0, outputSizeZ > 0
// launch: gridSizeX * blockSizeX = inputSizeX * outputSizeY * outputSizeZ, gridSizeY = inputSizeY, gridSizeZ = inputSizeZ

extern "C" __global__ void kernel_entry(float* input, int inputSizeX, int inputSizeY, int inputSizeZ, float* output, int outputSizeX, int outputSizeY, int outputSizeZ, float dx, float dy, float dz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y;
    long long z = blockIdx.z;

    if (x >= inputSizeX || y >= inputSizeY || z >= inputSizeZ) return;

    float sum = 0.0f;
    for (int dx_off = -outputSizeX / 2; dx_off <= outputSizeX / 2; ++dx_off) {
        for (int dy_off = -outputSizeY / 2; dy_off <= outputSizeY / 2; ++dy_off) {
            for (int dz_off = -outputSizeZ / 2; dz_off <= outputSizeZ / 2; ++dz_off) {
                long long x_idx = x + dx_off * inputSizeX;
                long long y_idx = y + dy_off * inputSizeY;
                long long z_idx = z + dz_off;

                if (x_idx >= 0 && x_idx < inputSizeX && y_idx >= 0 && y_idx < inputSizeY && z_idx >= 0 && z_idx < inputSizeZ) {
                    float dist2 = dx_off * dx_off + dy_off * dy_off + dz_off * dz_off;
                    sum += input[z_idx * inputSizeY * inputSizeX + y_idx * inputSizeX + x_idx] * expf(-dist2);
                }
            }
        }
    }

    output[z * outputSizeY * outputSizeX + y * outputSizeX + x] = sum; // Removed the atomicAdd and if condition
}
