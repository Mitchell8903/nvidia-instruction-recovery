// task: Detect and count 2D extreme wind events over a threshold (int).
// injection_type: safe

// args:   data: input 2D array of wind speeds, threshold: int threshold value for extreme events
// bounds: data is a 2D array with dimensions width x height
// launch: grid stride loop

extern "C" __global__ void kernel_entry(int* data, int width, int height, int threshold, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    int local_count = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = idx + i;
            const int ny = idy + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                if (data[ny * width + nx] > threshold) {
                    local_count++;
                }
            }
        }
    }

    __shared__ int shared_count[16];
    int shared_idx = threadIdx.x % 16;
    shared_count[shared_idx] = local_count;
    __syncthreads();

    for (int s = 8; s > 0; s >>= 1) {
        if (shared_idx < s) {
            shared_count[shared_idx] += shared_count[shared_idx + s];
        }
        __syncthreads();
    }

    if (shared_idx == 0) {
        atomicAdd(result, shared_count[0]);
    }
}
