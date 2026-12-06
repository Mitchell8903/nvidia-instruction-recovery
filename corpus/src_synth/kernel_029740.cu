// task: Fast JFA propagation step (float, variable jump distance).
// injection_type: waw_data_race

// args:   input: input array of floats, jumpDistances: array of jump distances, output: output array of floats
// bounds: 0 <= i < gridDim.x * blockDim.x
// launch: (gridDim.x, blockDim.x)

extern "C" __global__ void kernel_entry(float* input, float* jumpDistances, float* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;
        // WAW data race vulnerability: non-atomic write to the same address
        output[idx] = 0.0f;  // Remove this line and introduce a plain non-atomic write below
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dx == 0 && dy == 0) continue;
                int nx = x + dx * jumpDistances[y * width + x];
                int ny = y + dy * jumpDistances[y * width + x];
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    output[idx] += input[ny * width + nx];
                }
            }
        }
    }
}
