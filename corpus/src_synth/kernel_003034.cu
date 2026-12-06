// task: Accumulate radiance contribution to pixel buffer (float, atomicAdd).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   out: output pixel buffer, in: input sample values, w: weight array, nx: width, ny: height, ns: number of samples per pixel
// bounds: 0 <= x < nx, 0 <= y < ny, 0 <= s < ns
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny

extern "C" __global__ void kernel_entry(float* out, const float* in, const float* w, int nx, int ny, int ns) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    float sum = 0.0f;
    for (int s = 0; s < ns; ++s) {
        int idx = x + y * nx + s * nx * ny + 1; // Out-of-bounds read here
        sum += in[idx] * w[s];
    }

    atomicAdd(&out[x + y * nx], sum);
}
