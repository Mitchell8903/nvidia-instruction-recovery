// task: Compute 3D Euclidean distance transform using multi-pass algorithm (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input 3D volume, output: Output 3D volume, dimX: X dimension, dimY: Y dimension, dimZ: Z dimension
// bounds: input and output must be at least dimX x dimY x dimZ in size
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* input, float* output, int dimX, int dimY, int dimZ) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(dimX) * dimY * dimZ) return;

    const int x = idx % dimX;
    const int y = (idx / dimX) % dimY;
    const int z = idx / (dimX * dimY);

    float dist = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                const int nx = x + i;
                const int ny = y + j;
                const int nz = z + k;

                if (nx >= 0 && nx < dimX && ny >= 0 && ny < dimY && nz >= 0 && nz < dimZ) {
                    float d = input[nz * dimY * dimX + ny * dimX + nx];
                    dist = fmax(dist, d);
                }
            }
        }
    }

    // WAW data race injection: remove the conditional guard
    output[z * dimY * dimX + y * dimX + x] = dist;
}
