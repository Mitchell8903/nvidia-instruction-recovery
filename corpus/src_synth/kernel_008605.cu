// task: RGB to LAB conversion (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* rgb - input RGB data (N elements), float* lab - output LAB data (3*N elements)
// bounds: N > 0, grid-stride loop
// launch: 1 block per pixel, linear memory layout for inputs and outputs

__device__ float f(float x) {
    if (x > 216. / 24389.) return cbrtf(x);
    else return 841. / 108. * x + 4. / 27.;
}

__device__ void rgb_to_lab(const float* rgb, float* lab, int i) {
    const float r = rgb[i * 3];
    const float g = rgb[i * 3 + 1];
    const float b = rgb[i * 3 + 2];

    float fx = f(r / 255. * 0.4124 + g / 255. * 0.3576 + b / 255. * 0.1805);
    float fy = f(r / 255. * 0.2126 + g / 255. * 0.7152 + b / 255. * 0.0722);
    float fz = f(r / 255. * 0.0193 + g / 255. * 0.1192 + b / 255. * 0.9505);

    lab[i * 3] = 116. * fy - 16.;
    lab[i * 3 + 1] = 500. * (fx - fy);
    lab[i * 3 + 2] = 200. * (fy - fz);
}

extern "C" __global__ void kernel_entry(float* rgb, float* lab, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= N) rgb_to_lab(rgb, lab, i); // Injected out-of-bounds read
}
