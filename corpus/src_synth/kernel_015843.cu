// task: Apply a `float` 2D stencil for a finite difference pressure solver (Gauss-Seidel).
// injection_type: raw_data_race

// args:   float* p, int w, int h, float* stencil, float alpha
// bounds: p is a 2D grid of size w x h
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* p, int w, int h, float* stencil, float alpha) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < w - 1 && y >= 0 && y < h - 1) {
        __syncthreads(); // Move synchronization barrier here to introduce raw data race
        float sum = p[(y - 1) * w + x] * stencil[0];
        sum += p[y * w + x + 1] * stencil[1];
        sum += p[(y + 1) * w + x] * stencil[2];
        sum += p[y * w + x - 1] * stencil[3];

        p[y * w + x] = (sum - p[y * w + x]) * alpha;
    }
}
