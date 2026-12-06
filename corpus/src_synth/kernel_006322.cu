// task: Solve 2D Eikonal equation using Fast Sweeping Method (float, update distances in 8 directions)
// injection_type: safe

// args:   input grid dimensions (int width, int height), initial distances (float* dists)
// bounds: width > 0, height > 0, dists pointer must be allocated to width * height floats
// launch: minimum block size of 1x1, any grid size

extern "C" __global__ void kernel_entry(int width, int height, float* dists) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float min_dist = dists[idy * width + idx];
    __shared__ float shared_dists[3][3];

    if (threadIdx.x < 2 && threadIdx.y < 2) {
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                long long nx = idx + i;
                long long ny = idy + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    shared_dists[i + 1][j + 1] = dists[ny * width + nx];
                } else {
                    shared_dists[i + 1][j + 1] = -1.0f;
                }
            }
        }
    }

    __syncthreads();

    if (idx > 0 && idy > 0 && idx < width - 1 && idy < height - 1) {
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (shared_dists[i + 1][j + 1] != -1.0f) {
                    min_dist = fmin(min_dist, shared_dists[i + 1][j + 1]);
                }
            }
        }
    }

    dists[idy * width + idx] = min_dist + 1.0f;
}
