// task: Convert RGB to YUV (float, ITU-R BT.601, global memory)
// injection_type: safe

// args:   rgba: input RGBA image data, yuv: output YUV image data
// bounds: width and height are powers of 2, grid-stride loop
// launch: 1 block per pixel

extern "C" __global__ void kernel_entry(float* rgba, float* yuv, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const long long r_idx = idx * 4;
    const long long g_idx = r_idx + 1;
    const long long b_idx = r_idx + 2;

    const float r = rgba[r_idx];
    const float g = rgba[g_idx];
    const float b = rgba[b_idx];

    // BT.601 conversion
    const float y = 0.299f * r + 0.587f * g + 0.114f * b;
    const float u = -0.147f * r - 0.289f * g + 0.436f * b;
    const float v = 0.615f * r - 0.515f * g - 0.100f * b;

    const long long y_idx = idx;
    const long long u_idx = height * width + (idx / (2 * blockDim.x)) * blockDim.x * 4 + (threadIdx.x / 2) * 2;
    const long long v_idx = u_idx + 1;

    yuv[y_idx] = y;
    if (threadIdx.x % 2 == 0) {
        yuv[u_idx] = u;
        yuv[v_idx] = v;
    }
}
