// task: Update 2D Lenia next state for float cells, applying an additional global perturbation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input 2D array, out: output 2D array, perturbation: global perturbation value
// bounds: grid size is fixed at 64x64
// launch: (1,1) block with (64,64) threads

__device__ float apply_perturbation(float cell_value, float perturbation) {
    return cell_value + perturbation;
}

extern "C" __global__ void kernel_entry(float* in, float* out, float perturbation) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 64 || y >= 64) {
        return;
    }

    out[y * 64 + x] = apply_perturbation(in[y * 64 + x], perturbation);
    out[(y + 1) * 64 + x] = apply_perturbation(in[y * 64 + x], perturbation); // Out-of-bounds write
}
