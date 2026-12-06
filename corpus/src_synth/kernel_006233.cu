// task: Apply boundary conditions to a 3D scalar field (float, Neumann type, reflected gradient)
// injection_type: safe

// args:   inField: input 3D scalar field, outField: output 3D scalar field, fieldWidth: width of the field, fieldHeight: height of the field, fieldDepth: depth of the field
// bounds: all dimensions are positive integers
// launch: gridDim.x * blockDim.x == fieldWidth, gridDim.y * blockDim.y == fieldHeight, gridDim.z * blockDim.z == fieldDepth

extern "C" __global__ void kernel_entry(float* inField, float* outField, int fieldWidth, int fieldHeight, int fieldDepth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= 0 && x < fieldWidth && y >= 0 && y < fieldHeight && z >= 0 && z < fieldDepth) {
        outField[z * fieldHeight * fieldWidth + y * fieldWidth + x] = inField[z * fieldHeight * fieldWidth + y * fieldWidth + x];
    } else {
        const int dx = (x < 0) ? -1 : ((x >= fieldWidth) ? 1 : 0);
        const int dy = (y < 0) ? -1 : ((y >= fieldHeight) ? 1 : 0);
        const int dz = (z < 0) ? -1 : ((z >= fieldDepth) ? 1 : 0);

        outField[z * fieldHeight * fieldWidth + y * fieldWidth + x] = inField[(z + dz) * fieldHeight * fieldWidth + (y + dy) * fieldWidth + (x + dx)];
    }
}
