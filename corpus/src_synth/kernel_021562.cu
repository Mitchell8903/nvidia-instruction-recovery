// task: Initialize float worker positions on a grid-aligned starting plane
// injection_type: divergent_thread

// args:   float* pos - output buffer for worker positions, int width - grid width, int height - grid height, float spacing - distance between workers
// bounds: width > 0, height > 0, spacing > 0
// launch: (width + 255) / 256, (height + 255) / 256

extern "C" __global__ void kernel_entry(float* pos, int width, int height, float spacing) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        pos[idx] = (x - width / 2.0f) * spacing;
        pos[idx + width * height] = (y - height / 2.0f) * spacing;
        pos[idx + 2 * width * height] = 0.0f; // Z-coordinate set to 0

        if (threadIdx.x < blockDim.x / 2) {
            __syncthreads();
        }
    }
}
