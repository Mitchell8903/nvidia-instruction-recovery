// task: Compute 3D gradient magnitude (instantaneous dip), single precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: input 3D volume, out_grad: output gradient magnitudes, sizeX: grid width, sizeY: grid height, sizeZ: grid depth
// bounds: sizeX > 0, sizeY > 0, sizeZ > 0, indices are within bounds after padding
// launch: 1D grid with sizeX * sizeY * sizeZ blocks

extern "C" __global__ void kernel_entry(const float* in_data, float* out_grad, int sizeX, int sizeY, int sizeZ) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeX * sizeY * sizeZ) return;

    const int x = idx % sizeX;
    const int y = (idx / sizeX) % sizeY;
    const int z = idx / (sizeX * sizeY);

    __shared__ float s_data[3];

    if (x > 0 && x < sizeX - 1 && y > 0 && y < sizeY - 1 && z > 0 && z < sizeZ - 1) {
        const int idx = x + y * sizeX + z * sizeX * sizeY;
        s_data[0] = in_data[idx - 1];
        s_data[1] = in_data[idx + 1];
        s_data[2] = in_data[idx];

        __syncthreads();

        const float dx = s_data[1] - s_data[0];
        const float dy = in_data[idx - sizeX * sizeY] - in_data[idx + sizeX * sizeY];
        const float dz = in_data[idx - sizeX] - in_data[idx + sizeX];

        out_grad[idx + 1] = sqrtf(dx * dx + dy * dy + dz * dz); // Injected oob write
    } else {
        out_grad[idx] = 0.0f;
    }
}
