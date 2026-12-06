// task: Im2Col transformation with strided access, NCHW, float32.
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, int row_size, int col_size, int channels, int kernel_size, int stride) {
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (c >= channels || n >= row_size - kernel_size + 1) return;

    for (int k = 0; k < kernel_size; ++k) {
        for (int l = 0; l < kernel_size; ++l) {
            const int dst_idx = c * kernel_size * kernel_size + k * kernel_size + l;
            const int src_idx = n * stride + k + (c * col_size + l) * row_size;

            if (src_idx >= row_size * col_size) continue;

            // Introduce the WAR data race by removing the synchronization barrier
            dst_data[dst_idx] = src_data[src_idx];
        }
    }
}
