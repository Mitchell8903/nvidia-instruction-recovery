// task: Compute gravitational potential on a grid from particle masses (float, FFT-based solution - specific step of FFT)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   f *in* input particle masses, float *out* output potential, int nx *in* grid size
// bounds: in[0:nx*nx], out[0:nx*nx]
// launch: (gridSizeX, gridSizeY) = ((nx+255)/256, (nx+255)/256), (blockSizeX, blockSizeY) = (256, 256)

extern "C" __global__ void kernel_entry(float *in, float *out, int nx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= nx) return;

    const int linearIdx = idy * nx + idx;

    float potential = 0.0f;

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < nx; ++j) {
            if (linearIdx == i * nx + j) continue;
            const float dx = idx - i;
            const float dy = idy - j;
            const float r2 = dx * dx + dy * dy;
            if (r2 > 0.0f) {
                potential += in[i * nx + j] / sqrt(r2);
            }
        }
    }

    out[linearIdx] = potential; // WAW race introduced here
}
