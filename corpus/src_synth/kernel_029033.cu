// task: Compute squared Euclidean distance between two point sets (float, all-pairs brute force)
// injection_type: oob_read

// args:   x1: input point set 1, y1: input point set 2, dists: output distances, n: number of points in each set
// bounds: 0 <= i < n, 0 <= j < n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* x1, float* y1, float* dists, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int j = 0; j <= n; ++j) { // Out-of-bounds read here
        float dx = x1[j] - x1[i];
        float dy = y1[j] - y1[i];
        dists[i * n + j] = dx * dx + dy * dy;
    }
}
