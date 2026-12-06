// task: Per-channel Gaussian blur 3x3 (float, in-place R, G, B channels)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_in: input image data (char*), width: image width (int), height: image height (int)
// bounds: width > 0, height > 0, src_in points to a valid memory region of size width * height * 3 bytes
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float gaussian(float x) {
    return (1.0f / (256 * M_PI)) * exp(-(x * x));
}

extern "C" __global__ void kernel_entry(char* src_in, int width, int height) {
    extern __shared__ float shared[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    long long linear_idx = ((long long)idy * width + idx) * 3;

    float r1, g1, b1;
    if (idx > 0 && idx < width - 1 && idy > 0 && idy < height - 1) {
        r1 = gaussian(-1.0f);
        g1 = gaussian(0.0f);
        b1 = gaussian(1.0f);
    } else {
        r1 = gaussian(0.0f);
        g1 = gaussian(1.0f);
        b1 = gaussian(2.0f);
    }

    float r0, g0, b0;
    if (idx > 0) {
        r0 = gaussian(-1.0f);
        g0 = gaussian(0.0f);
        b0 = gaussian(1.0f);
    } else {
        r0 = gaussian(0.0f);
        g0 = gaussian(1.0f);
        b0 = gaussian(2.0f);
    }

    float r, g, b;
    if (idx < width - 1) {
        r = gaussian(-1.0f);
        g = gaussian(0.0f);
        b = gaussian(1.0f);
    } else {
        r = gaussian(0.0f);
        g = gaussian(1.0f);
        b = gaussian(2.0f);
    }

    float rr, gg, bb;
    if (idy > 0) {
        rr = gaussian(-1.0f);
        gg = gaussian(0.0f);
        bb = gaussian(1.0f);
    } else {
        rr = gaussian(0.0f);
        gg = gaussian(1.0f);
        bb = gaussian(2.0f);
    }

    float rrr, ggg, bbb;
    if (idy < height - 1) {
        rrr = gaussian(-1.0f);
        ggg = gaussian(0.0f);
        bbb = gaussian(1.0f);
    } else {
        rrr = gaussian(0.0f);
        ggg = gaussian(1.0f);
        bbb = gaussian(2.0f);
    }

    shared[idx * 3 + 0] = (src_in[linear_idx + 0] * (r1 + r0 + r) +
                          src_in[linear_idx - width * 3 + 0] * (rrr + rr + r)) *
                         gaussian(0.0f);
    shared[idx * 3 + 1] = (src_in[linear_idx + 1] * (g1 + g0 + g) +
                          src_in[linear_idx - width * 3 + 1] * (ggg + gg + g)) *
                         gaussian(0.0f);
    shared[idx * 3 + 2] = (src_in[linear_idx + 2] * (b1 + b0 + b) +
                          src_in[linear_idx - width * 3 + 2] * (bbb + bb + b)) *
                         gaussian(0.0f);

    if (idx < blockDim.x / 2) {
        __syncthreads();
    }

    float out_r = shared[idx * 3 + 0];
    float out_g = shared[idx * 3 + 1];
    float out_b = shared[idx * 3 + 2];

    src_in[linear_idx + 0] = static_cast<char>(__float2int_rn(out_r));
    src_in[linear_idx + 1] = static_cast<char>(__float2int_rn(out_g));
    src_in[linear_idx + 2] = static_cast<char>(__float2int_rn(out_b));
}
