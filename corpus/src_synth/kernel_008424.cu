// task: Custom 2D transform (e.g., wave effect) `float` out-of-place (bilinear)
// injection_type: safe

// args:   in: input data array, out: output data array, w: width of the input image, h: height of the input image, cx, cy: center coordinates for transformation, scale: scaling factor for transformation
// bounds: 0 <= x < w, 0 <= y < h, 0 <= cx < w, 0 <= cy < h, scale > 0
// launch: (w + 31) / 32 * (h + 31) / 32

extern "C" __global__ void kernel_entry(float* in, float* out, int w, int h, float cx, float cy, float scale) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        float src_x = (x - cx) / scale + cx;
        float src_y = (y - cy) / scale + cy;

        int x1 = __float2int_rd(src_x);
        int y1 = __float2int_rd(src_y);
        int x2 = min(x1 + 1, w - 1);
        int y2 = min(y1 + 1, h - 1);

        float u = src_x - x1;
        float v = src_y - y1;

        float q11 = in[y1 * w + x1];
        float q12 = in[y1 * w + x2];
        float q21 = in[y2 * w + x1];
        float q22 = in[y2 * w + x2];

        float value = (1 - u) * ((1 - v) * q11 + v * q21) + u * ((1 - v) * q12 + v * q22);
        out[y * w + x] = value;
    }
}
