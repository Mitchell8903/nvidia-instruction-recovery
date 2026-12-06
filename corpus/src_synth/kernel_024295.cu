// task: Bilinear 2D image interpolation with constant-value padding (float, value=0.5)
// injection_type: divergent_thread

// args:   out - output image buffer, float*
//         in  - input image buffer, float*
//         ow  - output image width, int
//         oh  - output image height, int
//         iw  - input image width, int
//         ih  - input image height, int
// bounds: 0 <= x < ow, 0 <= y < oh
// launch: (ow + 31) / 32 * (oh + 31) / 32

extern "C" __global__ void kernel_entry(float* out, float* in, int ow, int oh, int iw, int ih) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= ow || y >= oh) return;

    float u = static_cast<float>(x) / ow * (iw - 1);
    float v = static_cast<float>(y) / oh * (ih - 1);

    int x0 = static_cast<int>(u);
    int y0 = static_cast<int>(v);
    int x1 = min(x0 + 1, iw - 1);
    int y1 = min(y0 + 1, ih - 1);

    float xu = u - x0;
    float yv = v - y0;

    float q00 = in[y0 * iw + x0];
    float q10 = in[y0 * iw + x1];
    float q01 = in[y1 * iw + x0];
    float q11 = in[y1 * iw + x1];

    if (threadIdx.x < blockDim.x - 1) {
        __syncthreads();
    }

    out[y * ow + x] = (1 - xu) * ((1 - yv) * q00 + yv * q01) + xu * ((1 - yv) * q10 + yv * q11);
}
