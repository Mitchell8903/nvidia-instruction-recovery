// task: Fused JPEG YCbCr 4:4:4 to 4:2:0 conversion and FDCT for Cb plane (float)
// injection_type: oob_read

// args:   src_y: input Y plane, src_cb: input Cb plane, dst_y: output Y plane, dst_cb: output Cb plane, width: image width in pixels, height: image height in pixels
// bounds: 0 <= x < width, 0 <= y < height, 0 <= cb_x < width/2, 0 <= cb_y < height/2
// launch: (blockSizeX * 8, blockSizeY * 4)

extern "C" __global__ void kernel_entry(const float* src_y, const float* src_cb, float* dst_y, float* dst_cb, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Calculate Cb index
    long long cb_x = x / 2;
    long long cb_y = y / 2;

    // Fetch Y values for the block
    __shared__ float s_y[8][16];
    int row_offset = threadIdx.y * blockDim.x + threadIdx.x;
    s_y[threadIdx.y][threadIdx.x] = src_y[row_offset + x * height + y]; // Original line
    __syncthreads();

    // Fetch Cb values for the block
    __shared__ float s_cb[8][8];
    s_cb[threadIdx.y][threadIdx.x] = src_cb[row_offset / 2 + cb_x * (height / 2) + cb_y]; // Original line
    __syncthreads();

    // Compute FDCT for the Cb plane
    if (x % 2 == 0 && y % 2 == 0) {
        float sum[4] = {0};
        int idx;
        for (int k = 0; k < 8; ++k) {
            sum[0] += s_cb[threadIdx.y][k]; // Original line
            sum[1] += s_cb[k][threadIdx.x]; // Original line
            sum[2] += s_cb[k][threadIdx.x + 4]; // Original line
            sum[3] += s_cb[threadIdx.y + 4][k]; // Original line
        }
        for (int k = 0; k < 4; ++k) {
            dst_cb[idx++] = sum[k];
        }
    }

    __syncthreads();
}
